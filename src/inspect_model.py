#!/usr/bin/env python
"""Inspect a CellViT++ checkpoint: config, module tree, and the shapes of every
hidden feature map we may pool from, on one real 1024x1024 tile."""
import argparse, importlib, inspect, json, os, pkgutil, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.environ["CELLVIT_REPO"])        # CellViT++ code, unmodified


def unflatten(d, sep="."):
    out = {}
    for k, v in d.items():
        cur = out
        *parents, leaf = k.split(sep)
        for p in parents:
            cur = cur.setdefault(p, {})
        cur[leaf] = v
    return out


def find_class(name):
    import cellvit.models as pkg
    for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        try:
            m = importlib.import_module(info.name)
        except Exception:
            continue
        if hasattr(m, name):
            return getattr(m, name), info.name
    raise ImportError(f"class {name} not found under cellvit.models")


def build_model(ckpt):
    conf = ckpt["config"]
    if any("." in k for k in conf):
        conf = unflatten(conf)
    arch = ckpt["arch"]
    cls, modname = find_class(arch)
    params = inspect.signature(cls.__init__).parameters
    kw = dict(num_nuclei_classes=conf["data"]["num_nuclei_classes"],
              num_tissue_classes=conf["data"]["num_tissue_classes"])
    if arch == "CellViTSAM":
        kw.update(model_path=None, vit_structure=conf["model"]["backbone"],
                  regression_loss=conf["model"].get("regression_loss", False))
    else:
        raise NotImplementedError(f"{arch}: constructor args {list(params)}")
    kw = {k: v for k, v in kw.items() if k in params}
    model = cls(**kw)
    res = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    return model, conf, arch, modname, kw, res


def pick_tile(wsi_path, size=1024):
    import openslide
    s = openslide.OpenSlide(wsi_path)
    W, H = s.dimensions
    mpp = float(s.properties.get("openslide.mpp-x", "nan"))
    thumb = np.asarray(s.get_thumbnail((2048, 2048)).convert("L"), dtype=np.float32)
    scale = W / thumb.shape[1]
    t = max(4, int(round(size / scale)))
    best = None
    for y in range(0, thumb.shape[0] - t, max(1, t // 2)):
        for x in range(0, thumb.shape[1] - t, max(1, t // 2)):
            m = thumb[y:y + t, x:x + t].mean()
            if 90 < m < 200 and (best is None or m < best[0]):   # tissue, not background or pen
                best = (m, x, y)
    _, x, y = best
    X, Y = int(x * scale), int(y * scale)
    img = s.read_region((X, Y), 0, (size, size)).convert("RGB")
    return img, {"wsi": str(wsi_path), "mpp": mpp, "xy_level0": [X, Y], "size": size}


def describe(o):
    if torch.is_tensor(o):
        return {"shape": list(o.shape), "dtype": str(o.dtype)}
    if isinstance(o, (list, tuple)):
        return [describe(v) for v in o]
    if isinstance(o, dict):
        return {k: describe(v) for k, v in o.items()}
    return type(o).__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wsi", help="whole-slide image to cut one tile from")
    ap.add_argument("--image", help="or: a PNG tile (resized to 1024)")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()
    Path(args.outdir).mkdir(exist_ok=True)
    Path(args.figdir).mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location="cpu")
    print("checkpoint keys:", list(ckpt.keys()))
    model, conf, arch, modname, kw, res = build_model(ckpt)
    print(f"arch={arch} (class from {modname}), constructor kwargs={kw}")
    print(f"state_dict: {len(res.missing_keys)} missing, {len(res.unexpected_keys)} unexpected")
    model.eval().to(dev)

    # module tree, depth <= 3, with parameter counts
    tree = []
    for name, m in model.named_modules():
        if name and name.count(".") <= 2:
            n = sum(p.numel() for p in m.parameters())
            tree.append(f"{name:60s} {type(m).__name__:28s} {n/1e6:8.2f}M")
    Path(args.outdir, "model_modules.txt").write_text("\n".join(tree))

    # hooks on every candidate feature map
    rec = {}
    def fwd(name):
        def h(m, i, o): rec[name] = describe(o)
        return h
    def pre(name):
        def h(m, i): rec[name + " [input]"] = describe(i)
        return h
    for n in ["encoder", "decoder0", "decoder1", "decoder2", "decoder3"]:
        if hasattr(model, n):
            getattr(model, n).register_forward_hook(fwd(n))
    branches = [b for b in ["nuclei_binary_map_decoder", "hv_map_decoder",
                            "nuclei_type_maps_decoder"] if hasattr(model, b)]
    for b in branches:
        br = getattr(model, b)
        for sub in ["bottleneck_upsampler", "decoder3_upsampler", "decoder2_upsampler",
                    "decoder1_upsampler", "decoder0_header"]:
            if hasattr(br, sub):
                getattr(br, sub).register_forward_hook(fwd(f"{b}.{sub}"))
        if hasattr(br, "decoder0_header"):
            br.decoder0_header.register_forward_pre_hook(pre(f"{b}.decoder0_header"))

    # input tile
    if args.image:
        img = Image.open(args.image).convert("RGB").resize((1024, 1024), Image.LANCZOS)
        tile_info = {"image": args.image}
    else:
        img, tile_info = pick_tile(args.wsi)
    norm = conf.get("transformations", {}).get("normalize", {})
    mean = np.array(norm.get("mean", (0.5, 0.5, 0.5)), dtype=np.float32)
    std = np.array(norm.get("std", (0.5, 0.5, 0.5)), dtype=np.float32)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(dev)

    amp = bool(conf.get("training", {}).get("mixed_precision", True)) and dev == "cuda"
    fwd_kw = {"retrieve_tokens": True} if "retrieve_tokens" in inspect.signature(model.forward).parameters else {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = model(x, **fwd_kw)

    summary = {
        "arch": arch, "model_class_module": modname, "constructor_kwargs": kw,
        "state_dict_missing": res.missing_keys[:20], "state_dict_unexpected": res.unexpected_keys[:20],
        "normalize": {"mean": mean.tolist(), "std": std.tolist()}, "amp": amp,
        "tile": tile_info, "input_shape": list(x.shape),
        "outputs": describe(out), "hooked": rec,
        "branches": branches,
        "num_nuclei_classes": conf["data"]["num_nuclei_classes"],
        "peak_gpu_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None,
    }

    # quick sanity numbers from the predictions
    nb = torch.softmax(out["nuclei_binary_map"].float(), 1)[0, 1]
    summary["foreground_fraction"] = round(float((nb > 0.5).float().mean()), 4)
    if "nuclei_type_map" in out:
        nt = out["nuclei_type_map"].float().argmax(1)[0]
        vals, cnts = torch.unique(nt[nb > 0.5], return_counts=True)
        summary["type_pixels_in_foreground"] = {int(v): int(c) for v, c in zip(vals, cnts)}

    Path(args.outdir, "model_inspection.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["outputs", "hooked", "foreground_fraction",
                                              "peak_gpu_mem_GB"]}, indent=1))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(img); ax[0].set_title("input tile (0.25 µm/px)")
        ax[1].imshow(nb.cpu(), vmin=0, vmax=1); ax[1].set_title("nucleus probability")
        if "nuclei_type_map" in out:
            t = nt.cpu().numpy().astype(float); t[nb.cpu().numpy() <= 0.5] = np.nan
            ax[2].imshow(t, cmap="tab10", interpolation="nearest"); ax[2].set_title("type map (argmax)")
        for a in ax: a.axis("off")
        fig.tight_layout(); fig.savefig(Path(args.figdir, "inspect_tile.png"), dpi=100)
        print("figure written")
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
