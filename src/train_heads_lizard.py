#!/usr/bin/env python
"""Lizard: frozen CellViT features -> linear / MLP heads. Test metrics (6-class, immune subtypes,
merged 3-class) with patch-level bootstrap CIs and paired differences, plus few-shot curves."""
import argparse, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

NAMES = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"]  # labels 1..6 -> 0..5
K = 6
IMMUNE3 = [2, 3, 4]                     # lymphocyte, plasma, eosinophil
# CellViT PanNuke channels: 1 neoplastic, 2 inflammatory, 3 connective, 4 dead, 5 epithelial -> Lizard index
PANNUKE_TO_LIZARD = {1: 1, 2: 2, 3: 5, 4: 2, 5: 1}
FEATURES = ["tok_e1", "tok_e2", "tok_e2_pca64", "tok_e2_pca512", "dec_nt_eighth", "dec_nt_quarter",
            "dec_nt_half", "dec_nt_full", "dec_nt_head", "dec_nt_ds", "tok_e2+dec_nt_full", "builtin_probs"]
FEWSHOT_FEATURES = ["tok_e2", "tok_e2_pca64", "dec_nt_eighth", "dec_nt_quarter", "dec_nt_half", "dec_nt_full", "builtin_probs"]
REFERENCE, BUILTIN = "tok_e1", "cellvit_builtin / fixed map"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(path):
    d = np.load(path)
    D = {k: d[k] for k in d.files}
    D["y"] = D["gt_type"].astype(int) - 1
    D["builtin_probs"] = D["nt_soft"][:, 1:].astype(np.float32)
    D["tok_e2+dec_nt_full"] = np.concatenate([D["tok_e2"], D["dec_nt_full"]], 1)
    return D


# ---------- heads ----------
class Head(nn.Module):
    def __init__(self, d, h, k=K):
        super().__init__()
        self.net = nn.Linear(d, k) if h == 0 else \
            nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, k))
    def forward(self, x):
        return self.net(x)


def train_head(Xtr, ytr, Xva=None, yva=None, hidden=0, seed=0, epochs=40, lr=1e-3, wd=1e-4, bs=512):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr.astype(np.float32))
    T = lambda X: torch.tensor(sc.transform(X.astype(np.float32)), dtype=torch.float32, device=DEV)
    Xt, yt = T(Xtr), torch.tensor(ytr, device=DEV)
    w = torch.tensor(len(ytr) / (K * np.bincount(ytr, minlength=K).clip(1)), dtype=torch.float32, device=DEV)
    m, lossf = Head(Xt.shape[1], hidden).to(DEV), nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    Xv = T(Xva) if Xva is not None else None
    best = (-1.0, None)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(yt), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); lossf(m(Xt[b]), yt[b]).backward(); opt.step()
        if Xv is not None:
            m.eval()
            with torch.no_grad():
                f = macro_f1(yva, m(Xv).argmax(1).cpu().numpy(), range(K))
            if f > best[0]:
                best = (f, {k: v.clone() for k, v in m.state_dict().items()})
    if Xv is not None:
        m.load_state_dict(best[1])
    m.eval()
    return sc, m, best[0]


def predict(sc, m, X, bs=65536):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(sc.transform(X[i:i + bs].astype(np.float32)), dtype=torch.float32, device=DEV)
            out.append(torch.softmax(m(x), 1).cpu().numpy())
    return np.concatenate(out)


# ---------- metrics (fast, from confusion matrices) ----------
def cmat(y, p, k=K):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)

def f1_from_cm(cm, labels):
    tp = np.diag(cm).astype(float); row, col = cm.sum(1), cm.sum(0)
    labels = [l for l in labels if row[l] > 0]                 # only classes present
    return float(np.mean([2 * tp[l] / (row[l] + col[l]) for l in labels])) if labels else np.nan

def macro_f1(y, p, labels):
    return f1_from_cm(cmat(y, p), list(labels))

def merge3(a):                          # epithelial -> 0, connective -> 1, any immune -> 2
    return np.where(a == 1, 0, np.where(a == 5, 1, 2))

def metrics(y, p):
    cm = cmat(y, p); row, col, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    per = [2 * tp[c] / (row[c] + col[c]) if row[c] + col[c] else 0.0 for c in range(K)]
    return {"macro6": f1_from_cm(cm, range(K)), "immune3": f1_from_cm(cm, IMMUNE3),
            "merged3": f1_from_cm(cmat(merge3(y), merge3(p), 3), range(3)),
            "bal_acc": float(np.mean([tp[c] / row[c] for c in range(K) if row[c]])),
            **{f"f1_{n}": float(v) for n, v in zip(NAMES, per)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--resdir", default="results")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--pred_out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--skip_fewshot", action="store_true")
    args = ap.parse_args()
    Path(args.resdir).mkdir(exist_ok=True); Path(args.figdir).mkdir(exist_ok=True)

    tr, va, te = (load(Path(args.feat_dir, f"lizard_{s}.npz")) for s in ["train", "val", "test"])
    # width control: area-weighted tokens compressed by PCA fitted on train only
    from sklearn.decomposition import PCA
    sc_tok = StandardScaler().fit(tr["tok_e2"].astype(np.float32))
    for kdim in (64, 512):
        pca = PCA(n_components=kdim, random_state=0).fit(sc_tok.transform(tr["tok_e2"].astype(np.float32)))
        for D in (tr, va, te):
            D[f"tok_e2_pca{kdim}"] = pca.transform(sc_tok.transform(D["tok_e2"].astype(np.float32))).astype(np.float32)
        print(f"PCA {kdim}: explained variance {pca.explained_variance_ratio_.sum():.3f}", flush=True)
    for name, D in [("train", tr), ("val", va), ("test", te)]:
        print(name, dict(zip(NAMES, np.bincount(D["y"], minlength=K))), flush=True)
    yte = te["y"]

    preds, info = {}, {}
    preds[BUILTIN] = np.vectorize(PANNUKE_TO_LIZARD.get)(te["builtin_probs"].argmax(1) + 1)
    info[BUILTIN] = {"dim": 5, "val_macro6": np.nan}
    for feat in FEATURES:
        t0 = time.time()
        for head, hidden in [("linear", 0), ("mlp", 256)]:
            probs, vals = [], []
            for sd in range(5):
                sc, m, vf = train_head(tr[feat], tr["y"], va[feat], va["y"], hidden=hidden, seed=sd)
                probs.append(predict(sc, m, te[feat])); vals.append(vf)
            key = f"{feat} / {head}"
            preds[key] = np.mean(probs, 0).argmax(1)
            info[key] = {"dim": tr[feat].shape[1], "val_macro6": float(np.mean(vals))}
        print(f"{feat:20s} " + "  ".join(f"{h}: macro6={metrics(yte, preds[f'{feat} / {h}'])['macro6']:.3f}"
                                          for h in ["linear", "mlp"]) + f"  ({time.time()-t0:.0f}s)", flush=True)

    # ---------- patch-level bootstrap via per-patch confusion matrices ----------
    patches, pidx = np.unique(te["patch_id"], return_inverse=True)
    P = len(patches)
    def per_patch_cm(y, p, k):
        cm = np.zeros((P, k * k), np.int64)
        np.add.at(cm, (pidx, y * k + p), 1)
        return cm.reshape(P, k, k)
    CM6 = {m_: per_patch_cm(yte, p, K) for m_, p in preds.items()}
    CM3 = {m_: per_patch_cm(merge3(yte), merge3(p), 3) for m_, p in preds.items()}
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(args.n_boot)])
    def boot(cm_patch, labels):
        cms = np.tensordot(W, cm_patch, axes=(1, 0))           # n_boot x k x k
        return np.array([f1_from_cm(c, labels) for c in cms])
    B6 = {m_: boot(CM6[m_], range(K)) for m_ in preds}
    BI = {m_: boot(CM6[m_], IMMUNE3) for m_ in preds}
    B3 = {m_: boot(CM3[m_], range(3)) for m_ in preds}

    ci = lambda a: np.nanpercentile(a, [2.5, 97.5])
    rows = []
    for key, p in preds.items():
        mt = metrics(yte, p)
        head = key.split(" / ")[1]
        ref = f"{REFERENCE} / {head}" if f"{REFERENCE} / {head}" in preds else f"{REFERENCE} / linear"
        r = {"method": key, **info[key], **mt}
        for tag, B, mkey in [("macro6", B6, "macro6"), ("immune3", BI, "immune3"), ("merged3", B3, "merged3")]:
            r[f"{tag}_lo"], r[f"{tag}_hi"] = ci(B[key])
            for cmp, cname in [(ref, "tok"), (BUILTIN, "builtin")]:
                if key != cmp:
                    d = B[key] - B[cmp]
                    r[f"{tag}_d_{cname}"] = mt[mkey] - metrics(yte, preds[cmp])[mkey]
                    r[f"{tag}_d_{cname}_lo"], r[f"{tag}_d_{cname}_hi"] = ci(d)
        rows.append(r)

    cols = sorted({c for r in rows for c in r}, key=lambda c: (c != "method", c))
    with open(Path(args.resdir, "lizard_heads.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    def cell(r, tag):
        return f"{r[tag]:.3f} [{r[tag+'_lo']:.3f}, {r[tag+'_hi']:.3f}]"
    def dcell(r, tag, cname):
        k = f"{tag}_d_{cname}"
        return "–" if k not in r else f"{r[k]:+.3f} [{r[k+'_lo']:+.3f}, {r[k+'_hi']:+.3f}]"
    md = [f"Lizard test: {len(yte)} matched non-edge nuclei in {P} patches. Heads trained on the (subsampled) train split, "
          f"epochs chosen on val, 5 seeds averaged. 95% CIs: {args.n_boot} patch-level bootstrap resamples.\n",
          "| Method | Dim | 6-class macro-F1 | Δ vs tok_e1 | Immune (lym/pla/eos) macro-F1 | Δ immune vs tok_e1 | "
          "Merged 3-class macro-F1 | Δ merged vs built-in | " + " | ".join(f"F1 {n}" for n in NAMES) + " |",
          "|" + "---|" * (8 + K)]
    for r in sorted(rows, key=lambda r: -r["macro6"]):
        md.append(f"| {r['method']} | {r['dim']} | {cell(r,'macro6')} | {dcell(r,'macro6','tok')} | {cell(r,'immune3')} | "
                  f"{dcell(r,'immune3','tok')} | {cell(r,'merged3')} | {dcell(r,'merged3','builtin')} | " +
                  " | ".join(f"{r['f1_'+n]:.3f}" for n in NAMES) + " |")
    Path(args.resdir, "lizard_heads.md").write_text("\n".join(md) + "\n")
    np.savez_compressed(args.pred_out, y=yte, patch_id=te["patch_id"], shared_frac=te["shared_frac"],
                        **{k.replace(" / ", "__"): v for k, v in preds.items()})
    print("\n" + "\n".join(md), flush=True)

    # ---------- few-shot curves (linear probe, fixed training length, no val) ----------
    if args.skip_fewshot:
        return
    ks, draws, fs = [5, 10, 25, 50, 100, 250, 1000], 5, []
    rng = np.random.default_rng(1)
    for feat in FEWSHOT_FEATURES:
        for k in ks:
            for dr in range(draws):
                idx = np.concatenate([rng.choice(np.where(tr["y"] == c)[0], min(k, (tr["y"] == c).sum()), replace=False)
                                      for c in range(K)])
                sc, m, _ = train_head(tr[feat][idx], tr["y"][idx], hidden=0, seed=dr, epochs=200,
                                      bs=min(512, len(idx)))
                p = predict(sc, m, te[feat]).argmax(1)
                mt = metrics(yte, p)
                fs.append((feat, k, dr, mt["macro6"], mt["immune3"]))
        print(f"few-shot {feat}: " + "  ".join(
            f"k={k}: {np.mean([r[3] for r in fs if r[0]==feat and r[1]==k]):.3f}" for k in ks), flush=True)
    with open(Path(args.resdir, "lizard_fewshot.csv"), "w") as f:
        f.write("feature,k_per_class,draw,macro6,immune3\n")
        for r in fs:
            f.write(",".join(map(str, r)) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for feat in FEWSHOT_FEATURES:
            for j, col in enumerate([3, 4]):
                mu = [np.mean([r[col] for r in fs if r[0] == feat and r[1] == k]) for k in ks]
                sd = [np.std([r[col] for r in fs if r[0] == feat and r[1] == k]) for k in ks]
                ax[j].errorbar(ks, mu, yerr=sd, marker="o", capsize=3, label=feat)
        bi = metrics(yte, preds[BUILTIN])
        for j, (key, title) in enumerate([("macro6", "6-class macro-F1"), ("immune3", "Immune subtypes (lym/pla/eos) macro-F1")]):
            ax[j].axhline(bi[key], color="k", ls="--", lw=1, label="CellViT built-in (zero-shot)")
            ax[j].set_xscale("log"); ax[j].set_xlabel("labelled nuclei per class"); ax[j].set_title(title)
        ax[0].set_ylabel("test score"); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(Path(args.figdir, "lizard_fewshot.png"), dpi=150)
        print("figure written")
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
