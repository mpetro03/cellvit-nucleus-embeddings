#!/usr/bin/env python
"""Per-nucleus features from a frozen CellViT-SAM-H on CoNSeP.

For every predicted nucleus: pooled encoder-token and decoder features, CellViT's own
type probabilities, geometry, and the matched ground-truth label (4 merged classes)."""
import argparse, glob, sys, time
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_fill_holes, label as nd_label
from scipy.optimize import linear_sum_assignment
from skimage.morphology import remove_small_objects
from skimage.segmentation import find_boundaries, relabel_sequential, watershed

sys.path.insert(0, str(Path(__file__).parent))
from inspect_model import build_model          # also puts CellViT++ on sys.path

TYPE7_TO_4 = np.array([0, 1, 2, 3, 3, 4, 4, 4])  # CoNSeP 7 classes -> HoVer-Net 4 classes
CLASS4 = {1: "miscellaneous", 2: "inflammatory", 3: "epithelial", 4: "spindle"}


# ---------- HoVer-Net post-processing (as used by CellViT), 40x settings ----------
def hovernet_postproc(fg_prob, hv, object_size=10, ksize=21):
    blb = nd_label((fg_prob >= 0.5).astype(np.int32))[0]
    blb = remove_small_objects(blb, min_size=10)
    blb = (blb > 0).astype(np.int32)
    h = cv2.normalize(hv[0].astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    v = cv2.normalize(hv[1].astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    sh = cv2.Sobel(h, cv2.CV_64F, 1, 0, ksize=ksize)
    sv = cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=ksize)
    sh = 1 - cv2.normalize(sh, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sv = 1 - cv2.normalize(sv, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    overall = np.maximum(sh, sv) - (1 - blb)
    overall[overall < 0] = 0
    dist = -cv2.GaussianBlur(((1.0 - overall) * blb).astype(np.float32), (3, 3), 0)
    overall = (overall >= 0.4).astype(np.int32)
    marker = np.clip(blb - overall, 0, None)
    marker = binary_fill_holes(marker).astype(np.uint8)
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    marker = remove_small_objects(nd_label(marker)[0], min_size=object_size)
    inst = watershed(dist, markers=marker, mask=blb)
    return relabel_sequential(inst)[0].astype(np.int32)


# ---------- geometry, labels, matching ----------
def centroids(inst, n):
    ys, xs = np.nonzero(inst)
    ids = inst[ys, xs]
    area = np.bincount(ids, minlength=n + 1).astype(np.float64)
    cy = np.bincount(ids, weights=ys, minlength=n + 1) / np.maximum(area, 1)
    cx = np.bincount(ids, weights=xs, minlength=n + 1) / np.maximum(area, 1)
    return np.stack([cy[1:], cx[1:]], 1), area[1:]


def gt_types(inst_gt, type_map, n):
    m = inst_gt > 0
    counts = np.zeros((n + 1, 8), np.int64)
    np.add.at(counts, (inst_gt[m], type_map[m].astype(np.int64)), 1)
    counts[:, 0] = 0
    return counts[1:].argmax(1)


def match(pc, gc, max_dist):
    gt_idx = np.full(len(pc), -1)
    dist = np.full(len(pc), np.nan)
    if len(pc) == 0 or len(gc) == 0:
        return gt_idx, dist
    d = np.sqrt(((pc[:, None, :] - gc[None, :, :]) ** 2).sum(-1))
    r, c = linear_sum_assignment(np.where(d <= max_dist, d, 1e6))
    ok = d[r, c] <= max_dist
    gt_idx[r[ok]], dist[r[ok]] = c[ok], d[r[ok], c[ok]]
    return gt_idx, dist


# ---------- pooling (GPU) ----------
def mask_mean(feat, inst_t, n):
    """feat: C x H x W at the same size as inst_t; returns n x C."""
    C = feat.shape[0]
    idx = inst_t.reshape(-1)
    s = torch.zeros(C, n + 1, device=feat.device).index_add_(1, idx, feat.reshape(C, -1).float())
    c = torch.bincount(idx, minlength=n + 1).clamp(min=1).float()
    return (s / c)[:, 1:].T.contiguous()


def grid_pool(grid, inst_1024, n):
    """grid: C x G x G over a 1024-px input. Returns unweighted mean of touched cells (E1),
    pixel-weighted mean (E2), fraction of pixels in cells shared with another nucleus, cells touched."""
    C, G, _ = grid.shape
    cell = inst_1024.shape[0] // G
    yy, xx = torch.nonzero(inst_1024 > 0, as_tuple=True)
    ids = inst_1024[yy, xx]
    tok = (yy // cell) * G + (xx // cell)
    uniq, cnt = torch.unique(ids * (G * G) + tok, return_counts=True)
    pi, ti, cnt = uniq // (G * G), uniq % (G * G), cnt.float()
    vec = grid.reshape(C, G * G).T.float()[ti]
    npair = torch.bincount(pi, minlength=n + 1).float()
    area = torch.bincount(pi, weights=cnt, minlength=n + 1)
    e1 = torch.zeros(n + 1, C, device=grid.device).index_add_(0, pi, vec) / npair.clamp(min=1)[:, None]
    e2 = torch.zeros(n + 1, C, device=grid.device).index_add_(0, pi, vec * cnt[:, None]) / area.clamp(min=1)[:, None]
    shared = (torch.bincount(ti, minlength=G * G)[ti] > 1).float()
    shfrac = torch.bincount(pi, weights=cnt * shared, minlength=n + 1) / area.clamp(min=1)
    return e1[1:], e2[1:], shfrac[1:], npair[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--consep_dir", required=True, help="folder containing Train/ and Test/")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--match_px", type=float, default=12.0, help="centroid match radius at 0.25 um/px")
    ap.add_argument("--swap_hv", action="store_true", help="debug: swap h/v channels")
    ap.add_argument("--limit", type=int, default=0, help="process only N tiles (quick test)")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    Path(args.figdir).mkdir(exist_ok=True)
    dev = "cuda"

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, conf, *_ = build_model(ckpt)
    model.eval().to(dev)
    norm = conf.get("transformations", {}).get("normalize", {})
    mean = np.array(norm.get("mean", (0.5, 0.5, 0.5)), np.float32)
    std = np.array(norm.get("std", (0.5, 0.5, 0.5)), np.float32)

    cap = {}
    def fwd(name):
        def h(m, i, o): cap[name] = o
        return h
    def pre(name):
        def h(m, i): cap[name] = i[0]
        return h
    nt, npb = model.nuclei_type_maps_decoder, model.nuclei_binary_map_decoder
    nt.decoder1_upsampler.register_forward_hook(fwd("nt_full"))
    nt.decoder2_upsampler.register_forward_hook(fwd("nt_half"))
    nt.decoder3_upsampler.register_forward_hook(fwd("nt_quarter"))
    nt.bottleneck_upsampler.register_forward_hook(fwd("nt_eighth"))
    nt.decoder0_header.register_forward_pre_hook(pre("nt_head"))
    npb.decoder1_upsampler.register_forward_hook(fwd("np_full"))

    tiles = []
    for split in ["Train", "Test"]:
        for p in sorted(glob.glob(f"{args.consep_dir}/{split}/Images/*.png")):
            if not Path(p).name.startswith("._"):
                tiles.append((split, p))
    if args.limit:
        tiles = tiles[: args.limit]

    rows = []
    for k, (split, p) in enumerate(tiles):
        t0 = time.time()
        stem = Path(p).stem
        img = np.asarray(Image.open(p).convert("RGB"))
        H0, W0 = img.shape[:2]
        img1024 = np.asarray(Image.fromarray(img).resize((1024, 1024), Image.LANCZOS), np.float32)
        x = torch.from_numpy((img1024 / 255.0 - mean) / std).permute(2, 0, 1)[None].to(dev)

        cap.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = model(x, retrieve_tokens=True)
        with torch.no_grad():
            up = lambda t: F.interpolate(t.float(), size=(H0, W0), mode="bilinear", align_corners=False)
            fg = up(torch.softmax(o["nuclei_binary_map"].float(), 1)[:, 1:2])[0, 0]
            hv = up(o["hv_map"])[0]
            ntp = up(torch.softmax(o["nuclei_type_map"].float(), 1))[0]

            hv_np = hv.cpu().numpy()
            if args.swap_hv:
                hv_np = hv_np[::-1]
            inst = hovernet_postproc(fg.cpu().numpy(), hv_np)
            n = int(inst.max())
            if n == 0:
                print(f"{stem}: no nuclei detected, skipped"); continue

            inst_t = torch.from_numpy(inst).long().to(dev)
            inst1024 = F.interpolate(inst_t[None, None].float(), size=(1024, 1024), mode="nearest")[0, 0].long()

            feats = {}
            tok = o["tokens"][0]
            feats["tok_e1"], feats["tok_e2"], shfrac, ntok = grid_pool(tok, inst1024, n)
            for name in ["nt_full", "nt_head", "nt_half", "nt_quarter", "nt_eighth", "np_full"]:
                feats["dec_" + name] = mask_mean(up(cap[name])[0], inst_t, n)
            ds = F.avg_pool2d(cap["nt_full"].float(), kernel_size=1024 // tok.shape[-1])[0]
            _, feats["dec_nt_ds"], _, _ = grid_pool(ds, inst1024, n)
            nt_soft = mask_mean(ntp, inst_t, n)
            fg_mean = mask_mean(fg[None], inst_t, n)[:, 0]

        # ground truth and matching (at 1000 px)
        lab = sio.loadmat(f"{args.consep_dir}/{split}/Labels/{stem}.mat")
        inst_gt = relabel_sequential(lab["inst_map"].astype(np.int32))[0]
        ng = int(inst_gt.max())
        gc, garea = centroids(inst_gt, ng)
        gt7 = gt_types(inst_gt, lab["type_map"], ng)
        pc, parea = centroids(inst, n)
        gt_idx, mdist = match(pc, gc, args.match_px)
        matched = gt_idx >= 0
        g7 = np.where(matched, gt7[np.clip(gt_idx, 0, None)], 0)

        np.savez_compressed(
            out / f"{split.lower()}_{stem}.npz",
            tile=np.array(stem), split=np.array(split.lower()),
            pred_id=np.arange(1, n + 1), centroid=pc.astype(np.float32), area=parea.astype(np.float32),
            fg_prob_mean=fg_mean.cpu().numpy().astype(np.float32),
            shared_frac=shfrac.cpu().numpy().astype(np.float32), n_tokens=ntok.cpu().numpy().astype(np.int16),
            matched=matched, gt_id=gt_idx + 1, match_dist=mdist.astype(np.float32),
            gt_type7=g7.astype(np.int8), gt_type4=TYPE7_TO_4[g7].astype(np.int8),
            nt_soft=nt_soft.cpu().numpy().astype(np.float32),
            inst_pred=inst.astype(np.uint16),
            **{k_: v.cpu().numpy().astype(np.float16) for k_, v in feats.items()},
        )
        tp = int(matched.sum())
        rows.append((split.lower(), stem, n, ng, tp, n - tp, ng - tp))
        print(f"[{k+1}/{len(tiles)}] {split}/{stem}: pred={n} gt={ng} matched={tp} "
              f"({time.time()-t0:.1f}s)", flush=True)

        if k == 0:   # QC figure: predicted outlines (red) and GT centroids (green)
            vis = img.copy()
            vis[find_boundaries(inst, mode="outer")] = (255, 0, 0)
            for y, x_ in gc.astype(int):
                cv2.circle(vis, (int(x_), int(y)), 3, (0, 255, 0), -1)
            Image.fromarray(vis).save(Path(args.figdir, f"qc_{split.lower()}_{stem}.png"))

    with open(out / "detection_summary.csv", "w") as f:
        f.write("split,tile,n_pred,n_gt,tp,fp,fn\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    tp, fp, fn = (sum(r[i] for r in rows) for i in (4, 5, 6))
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"\nDetection over {len(rows)} tiles: precision={P:.3f} recall={R:.3f} "
          f"F1={2*P*R/max(P+R,1e-9):.3f}  (CellViT++ paper, SAM-H zero-shot on CoNSeP: F1 0.772)")


if __name__ == "__main__":
    main()
