#!/usr/bin/env python
"""Per-nucleus features from a frozen CellViT-SAM-H on Lizard (HF: csmp-hub/lizard-mitosis).

256-px patches at 0.5 um/px are upscaled to 512 px (0.25 um/px), CellViT runs at native
resolution, nuclei are matched to (2x upscaled) ground truth. Saves only matched nuclei that do
not touch the patch border, mitosis excluded; train/val subsampled per class, test complete."""
import argparse, io, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.segmentation import find_boundaries, relabel_sequential

sys.path.insert(0, str(Path(__file__).parent))
from inspect_model import build_model
from extract_features import centroids, grid_pool, gt_types, hovernet_postproc, mask_mean, match

NAMES = {1: "neutrophil", 2: "epithelial", 3: "lymphocyte", 4: "plasma", 5: "eosinophil", 6: "connective"}
# per-class caps on saved nuclei (None = keep all); counts from the full splits
CAPS = {"train": {1: None, 2: 15000, 3: 15000, 4: 20000, 5: None, 6: 15000},
        "val":   {1: None, 2: 4000,  3: 4000,  4: 5000,  5: None, 6: 4000},
        "test":  {k: None for k in NAMES}}
COUNTS = {"train": {1: 3869, 2: 173064, 3: 81301, 4: 21643, 5: 2676, 6: 83762},
          "val":   {1: 1024, 2: 43524, 3: 19934, 4: 5684, 5: 575, 6: 20375}}


def dec(b):
    if isinstance(b, dict):
        b = b["bytes"]
    return np.array(Image.open(io.BytesIO(b)))


def keep_prob(split):
    p = np.ones(8)
    for k, cap in CAPS[split].items():
        if cap is not None:
            p[k] = min(1.0, cap / COUNTS[split][k])
    p[0] = p[7] = 0.0                      # background / mitosis never kept
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--match_px", type=float, default=12.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    Path(args.figdir).mkdir(exist_ok=True)
    dev = "cuda"
    rng = np.random.default_rng(0)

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
    nt = model.nuclei_type_maps_decoder
    nt.decoder1_upsampler.register_forward_hook(fwd("nt_full"))
    nt.decoder2_upsampler.register_forward_hook(fwd("nt_half"))
    nt.decoder3_upsampler.register_forward_hook(fwd("nt_quarter"))
    nt.bottleneck_upsampler.register_forward_hook(fwd("nt_eighth"))
    nt.decoder0_header.register_forward_pre_hook(lambda m, i: cap.__setitem__("nt_head", i[0]))

    for split in args.splits.split(","):
        df = pd.read_parquet(Path(args.data_dir, f"{split}.parquet"))
        if args.limit:
            df = df.iloc[: args.limit]
        pkeep = keep_prob(split)
        acc = {k: [] for k in ["patch_id", "centroid", "area", "shared_frac", "n_tokens", "gt_type",
                               "match_dist", "nt_soft", "tok_e1", "tok_e2", "dec_nt_full",
                               "dec_nt_half", "dec_nt_ds", "dec_nt_quarter", "dec_nt_eighth", "dec_nt_head"]}
        stats = dict(pred=0, gt=0, tp=0, edge=0, saved=0)
        t0 = time.time()
        for s in range(0, len(df), args.batch):
            rows = df.iloc[s: s + args.batch]
            imgs = [dec(r["image"])[..., :3] for _, r in rows.iterrows()]
            x = np.stack([np.asarray(Image.fromarray(im).resize((512, 512), Image.LANCZOS), np.float32)
                          for im in imgs])
            x = torch.from_numpy((x / 255.0 - mean) / std).permute(0, 3, 1, 2).to(dev)
            cap.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = model(x, retrieve_tokens=True)
            with torch.no_grad():
                fgB = torch.softmax(o["nuclei_binary_map"].float(), 1)[:, 1]
                ntB = torch.softmax(o["nuclei_type_map"].float(), 1)
                halfB = F.interpolate(cap["nt_half"].float(), size=(512, 512), mode="bilinear", align_corners=False)

            for b, (_, r) in enumerate(rows.iterrows()):
                inst = hovernet_postproc(fgB[b].cpu().numpy(), o["hv_map"][b].float().cpu().numpy())
                n = int(inst.max())
                inst_gt = relabel_sequential(dec(r["inst"]).astype(np.int32).repeat(2, 0).repeat(2, 1))[0]
                typ_gt = dec(r["type"]).repeat(2, 0).repeat(2, 1)
                ng = int(inst_gt.max())
                stats["gt"] += ng; stats["pred"] += n
                if n == 0:
                    continue
                gc, _ = centroids(inst_gt, ng)
                gt7 = gt_types(inst_gt, typ_gt, ng) if ng else np.zeros(0, int)
                pc, parea = centroids(inst, n)
                gidx, mdist = match(pc, gc, args.match_px)
                matched = gidx >= 0
                stats["tp"] += int(matched.sum())
                border = np.unique(np.concatenate([inst[0], inst[-1], inst[:, 0], inst[:, -1]]))
                edge = np.zeros(n, bool); edge[border[border > 0] - 1] = True
                stats["edge"] += int(edge.sum())
                lab = np.where(matched, gt7[np.clip(gidx, 0, None)], 0) if ng else np.zeros(n, int)
                keep = matched & ~edge & (rng.random(n) < pkeep[lab])
                if not keep.any():
                    continue

                with torch.no_grad():
                    inst_t = torch.from_numpy(inst).long().to(dev)
                    e1, e2, sh, ntok = grid_pool(o["tokens"][b], inst_t, n)
                    full = cap["nt_full"][b]
                    d_full = mask_mean(full, inst_t, n)
                    d_half = mask_mean(halfB[b], inst_t, n)
                    up512 = lambda t: F.interpolate(t[None].float(), size=(512, 512), mode="bilinear", align_corners=False)[0]
                    d_quarter = mask_mean(up512(cap["nt_quarter"][b]), inst_t, n)
                    d_eighth = mask_mean(up512(cap["nt_eighth"][b]), inst_t, n)
                    d_head = mask_mean(cap["nt_head"][b], inst_t, n)
                    ds = F.avg_pool2d(full[None].float(), kernel_size=512 // o["tokens"].shape[-1])[0]
                    _, d_ds, _, _ = grid_pool(ds, inst_t, n)
                    nts = mask_mean(ntB[b], inst_t, n)
                kk = torch.from_numpy(np.where(keep)[0]).to(dev)
                acc["patch_id"].append(np.full(int(keep.sum()), r["id"]))
                acc["centroid"].append(pc[keep].astype(np.float32))
                acc["area"].append(parea[keep].astype(np.float32))
                acc["gt_type"].append(lab[keep].astype(np.int8))
                acc["match_dist"].append(mdist[keep].astype(np.float32))
                for name, t, dt in [("shared_frac", sh, np.float32), ("n_tokens", ntok, np.int16),
                                    ("nt_soft", nts, np.float32), ("tok_e1", e1, np.float16),
                                    ("tok_e2", e2, np.float16), ("dec_nt_full", d_full, np.float16),
                                    ("dec_nt_half", d_half, np.float16), ("dec_nt_ds", d_ds, np.float16),
                                    ("dec_nt_quarter", d_quarter, np.float16), ("dec_nt_eighth", d_eighth, np.float16),
                                    ("dec_nt_head", d_head, np.float16)]:
                    acc[name].append(t[kk].cpu().numpy().astype(dt))
                stats["saved"] += int(keep.sum())

                if split == "test" and s == 0 and b == 0:
                    vis = np.asarray(Image.fromarray(imgs[0]).resize((512, 512), Image.LANCZOS)).copy()
                    vis[find_boundaries(inst, mode="outer")] = (255, 0, 0)
                    vis[find_boundaries(inst_gt, mode="inner")] = (0, 255, 0)
                    Image.fromarray(vis).save(Path(args.figdir, "qc_lizard_test_0.png"))

            if (s // args.batch) % 50 == 0:
                print(f"{split}: {min(s + args.batch, len(df))}/{len(df)} patches, saved {stats['saved']} nuclei "
                      f"({time.time() - t0:.0f}s)", flush=True)

        res = {k: np.concatenate(v) for k, v in acc.items()}
        np.savez(out / f"lizard_{split}.npz", **res)
        P = stats["tp"] / max(stats["pred"], 1); R = stats["tp"] / max(stats["gt"], 1)
        cls = np.bincount(res["gt_type"], minlength=7)
        print(f"\n{split}: {len(df)} patches, pred={stats['pred']} gt={stats['gt']} matched={stats['tp']} "
              f"edge={stats['edge']} | detection P={P:.3f} R={R:.3f} F1={2*P*R/max(P+R,1e-9):.3f}")
        print(f"{split}: saved {stats['saved']} nuclei:", {NAMES[k]: int(cls[k]) for k in NAMES}, "\n", flush=True)


if __name__ == "__main__":
    main()
