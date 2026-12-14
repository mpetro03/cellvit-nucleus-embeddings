#!/usr/bin/env python
"""Train identical lightweight heads on each per-nucleus feature type (CoNSeP train),
evaluate on CoNSeP test with tile-level bootstrap CIs and a token-sharing subgroup."""
import argparse, glob, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

NAMES = ["misc", "inflammatory", "epithelial", "spindle"]          # CoNSeP 4-class labels 1..4 -> 0..3
# CellViT PanNuke channels: 0 bg, 1 neoplastic, 2 inflammatory, 3 connective, 4 dead, 5 epithelial
PANNUKE_TO_CONSEP = {1: 2, 2: 1, 3: 3, 4: 0, 5: 2}                 # -> 0-based CoNSeP index
FEATURES = ["tok_e1", "tok_e2", "dec_nt_full", "dec_nt_head", "dec_nt_half",
            "dec_nt_quarter", "dec_nt_eighth", "dec_np_full", "dec_nt_ds"]
CONCAT = {"tok_e2+dec_nt_head": ["tok_e2", "dec_nt_head"]}
REFERENCE = "tok_e1"                                                # CellViT++ method


def load(feat_dir):
    D = {}
    for f in sorted(glob.glob(f"{feat_dir}/*.npz")):
        d = np.load(f)
        m = d["matched"] & (d["gt_type4"] > 0)
        k = int(m.sum())
        rec = {"split": np.full(k, str(d["split"])), "tile": np.full(k, str(d["tile"])),
               "y": d["gt_type4"][m].astype(int) - 1, "shared_frac": d["shared_frac"][m],
               "area": d["area"][m], "nt_soft": d["nt_soft"][m].astype(np.float32)}
        for name in FEATURES:
            rec[name] = d[name][m].astype(np.float32)
        for key, v in rec.items():
            D.setdefault(key, []).append(v)
    return {key: np.concatenate(v) for key, v in D.items()}


def metrics(y, p):
    per = f1_score(y, p, average=None, labels=range(4), zero_division=0)
    return {"macro_f1": f1_score(y, p, average="macro", labels=range(4), zero_division=0),
            "macro_f1_3cls": f1_score(y, p, average="macro", labels=[1, 2, 3], zero_division=0),
            "bal_acc": balanced_accuracy_score(y, p), **{f"f1_{n}": v for n, v in zip(NAMES, per)}}


# ---------- heads ----------
def lr_fit_predict(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    P = np.zeros((len(Xte), 4))
    P[:, clf.classes_] = clf.predict_proba(sc.transform(Xte))
    return P


class MLP(nn.Module):
    def __init__(self, d, h=256, k=4):
        super().__init__()
        self.net = nn.Linear(d, k) if h == 0 else \
            nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, k))
    def forward(self, x):
        return self.net(x)


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def mlp_train(Xtr, ytr, Xva=None, yva=None, epochs=60, seed=0, lr=1e-3, wd=1e-4, hidden=256):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(Xtr)
    Xt = torch.tensor(sc.transform(Xtr), dtype=torch.float32, device=DEV)
    yt = torch.tensor(ytr, device=DEV)
    w = torch.tensor(len(ytr) / (4 * np.bincount(ytr, minlength=4).clip(1)), dtype=torch.float32, device=DEV)
    model = MLP(Xt.shape[1], hidden).to(DEV)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xv = torch.tensor(sc.transform(Xva), dtype=torch.float32, device=DEV) if Xva is not None else None
    best = (-1.0, None, epochs)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(yt), 256):
            b = perm[i:i + 256]
            opt.zero_grad(); lossf(model(Xt[b]), yt[b]).backward(); opt.step()
        if Xv is not None:
            model.eval()
            with torch.no_grad():
                pv = model(Xv).argmax(1).cpu().numpy()
            f = f1_score(yva, pv, average="macro", labels=range(4), zero_division=0)
            if f > best[0]:
                best = (f, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
    if Xv is not None:
        model.load_state_dict(best[1])
    return sc, model, best


def mlp_predict(sc, model, X):
    model.eval()
    with torch.no_grad():
        X = torch.tensor(sc.transform(X), dtype=torch.float32, device=DEV)
        return torch.softmax(model(X), 1).cpu().numpy()


def run_feature(Xtr, ytr, gtr, Xte, folds, seeds, heads=(("linear", 0), ("mlp", 256))):
    out = {}
    for hname, hidden in heads:
        s, eps = [], []
        for tr, va in folds:
            _, _, (f, _, ep) = mlp_train(Xtr[tr], ytr[tr], Xtr[va], ytr[va], hidden=hidden)
            s.append(f); eps.append(ep)
        E = int(np.median(eps))
        probs = [mlp_predict(*mlp_train(Xtr, ytr, epochs=E, seed=sd, hidden=hidden)[:2], Xte) for sd in seeds]
        out[hname] = {"proba": np.mean(probs, 0), "cv_macro_f1": float(np.mean(s)), "param": f"epochs={E}"}
    return out


def bootstrap_indices(tiles, B, seed=0):
    rng = np.random.default_rng(seed)
    ut = np.unique(tiles)
    idx = {t: np.where(tiles == t)[0] for t in ut}
    return [np.concatenate([idx[t] for t in rng.choice(ut, len(ut))]) for _ in range(B)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--resdir", default="results")
    ap.add_argument("--pred_out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    Path(args.resdir).mkdir(exist_ok=True)

    D = load(args.feat_dir)
    tr, te = D["split"] == "train", D["split"] == "test"
    ytr, yte, gtr, tte = D["y"][tr], D["y"][te], D["tile"][tr], D["tile"][te]
    print("train class counts:", dict(zip(NAMES, np.bincount(ytr, minlength=4))))
    print("test  class counts:", dict(zip(NAMES, np.bincount(yte, minlength=4))))
    folds = list(GroupKFold(5).split(np.zeros(len(ytr)), ytr, gtr))

    preds = {}   # method -> predicted class on test
    info = {}
    # built-in CellViT types, fixed mapping
    nt = D["nt_soft"]
    preds["cellvit_builtin | fixed map"] = np.vectorize(PANNUKE_TO_CONSEP.get)(nt[te][:, 1:].argmax(1) + 1)
    info["cellvit_builtin | fixed map"] = {"dim": 5, "cv_macro_f1": np.nan, "param": "-"}
    # built-in probabilities, recalibrated with logistic regression
    feats = {name: D[name] for name in FEATURES}
    feats["cellvit_builtin_probs"] = nt[:, 1:]
    for cname, parts in CONCAT.items():
        feats[cname] = np.concatenate([D[p] for p in parts], 1)

    for name, X in feats.items():
        t0 = time.time()
        res = run_feature(X[tr], ytr, gtr, X[te], folds, seeds=range(5))
        for head, r in res.items():
            key = f"{name} | {head}"
            preds[key] = r["proba"].argmax(1)
            info[key] = {"dim": X.shape[1], "cv_macro_f1": r["cv_macro_f1"], "param": r["param"]}
        print(f"{name:22s} dim={X.shape[1]:5d}  " +
              "  ".join(f"{h}: test macroF1={f1_score(yte, preds[f'{name} | {h}'], average='macro'):.3f}"
                        for h in res) + f"  ({time.time()-t0:.0f}s)", flush=True)

    # metrics, bootstrap CIs, paired differences vs the CellViT++ reference
    boots = bootstrap_indices(tte, args.n_boot)
    mf = lambda y, p: f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)
    thr = float(np.median(D["shared_frac"][tr]))
    hi = D["shared_frac"][te] > thr
    rows = []
    for key, p in preds.items():
        m = metrics(yte, p)
        b = np.array([mf(yte[s], p[s]) for s in boots])
        head = key.split(" | ")[1]
        ref = preds.get(f"{REFERENCE} | {head}")
        if ref is not None and not key.startswith(REFERENCE):
            dlt = np.array([mf(yte[s], p[s]) - mf(yte[s], ref[s]) for s in boots])
            d_ci = (float(mf(yte, p) - mf(yte, ref)), *np.percentile(dlt, [2.5, 97.5]))
        else:
            d_ci = (np.nan, np.nan, np.nan)
        rows.append({"method": key, **info[key], **m,
                     "macro_f1_lo": np.percentile(b, 2.5), "macro_f1_hi": np.percentile(b, 97.5),
                     "delta_vs_tok_e1": d_ci[0], "delta_lo": d_ci[1], "delta_hi": d_ci[2],
                     "macro_f1_high_sharing": mf(yte[hi], p[hi]), "macro_f1_low_sharing": mf(yte[~hi], p[~hi])})

    cols = list(rows[0].keys())
    with open(Path(args.resdir, "consep_heads.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    fmt = lambda v: "–" if (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    md = ["| Method | Dim | Test macro-F1 [95% CI] | Δ vs tok_e1 [95% CI] | Bal. acc | " +
          " | ".join(f"F1 {n}" for n in NAMES) + " | 3-class macro-F1 | High / low token-sharing |",
          "|---|---|---|---|---|" + "---|" * 4 + "---|---|"]
    for r in sorted(rows, key=lambda r: -r["macro_f1"]):
        md.append(f"| {r['method'].replace(' | ', ' / ')} | {r['dim']} | {fmt(r['macro_f1'])} [{fmt(r['macro_f1_lo'])}, {fmt(r['macro_f1_hi'])}] | "
                  f"{fmt(r['delta_vs_tok_e1'])} [{fmt(r['delta_lo'])}, {fmt(r['delta_hi'])}] | {fmt(r['bal_acc'])} | " +
                  " | ".join(fmt(r[f'f1_{n}']) for n in NAMES) +
                  f" | {fmt(r['macro_f1_3cls'])} | {fmt(r['macro_f1_high_sharing'])} / {fmt(r['macro_f1_low_sharing'])} |")
    header = (f"CoNSeP test, {len(yte)} matched nuclei in 14 tiles; heads trained on {len(ytr)} nuclei in 27 tiles. "
              f"CIs: {args.n_boot} tile-level bootstrap resamples. Token-sharing split at train median ({thr:.2f}).\n\n")
    Path(args.resdir, "consep_heads.md").write_text(header + "\n".join(md) + "\n")
    np.savez_compressed(args.pred_out, y=yte, tile=tte, shared_frac=D["shared_frac"][te],
                        area=D["area"][te], **{k.replace(" | ", "__"): v for k, v in preds.items()})
    print("\n" + header + "\n".join(md))


if __name__ == "__main__":
    main()
