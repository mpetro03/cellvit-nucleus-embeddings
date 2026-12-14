#!/usr/bin/env python
"""3-class (inflammatory, epithelial, spindle) macro-F1 with tile-level bootstrap CIs and
paired differences, from the saved test predictions. Misc is excluded: 76% of test misc
nuclei come from one tile (test_11), which makes 4-class CIs unstable."""
import sys
import numpy as np
from sklearn.metrics import f1_score

d = np.load(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "results/consep_3class.md"
keep = d["y"] != 0
y, tiles = d["y"][keep], d["tile"][keep]
methods = [k for k in d.files if "__" in k]
f3 = lambda yy, pp: f1_score(yy, pp, average="macro", labels=[1, 2, 3], zero_division=0)

rng = np.random.default_rng(0)
ut = np.unique(tiles); idx = {t: np.where(tiles == t)[0] for t in ut}
boots = [np.concatenate([idx[t] for t in rng.choice(ut, len(ut))]) for _ in range(2000)]
P = {m: d[m][keep] for m in methods}
B = {m: np.array([f3(y[s], P[m][s]) for s in boots]) for m in methods}

def ci(a): return np.percentile(a, [2.5, 97.5])
rows = []
for m in methods:
    name, head = m.split("__")
    ref = f"tok_e1__{head}" if f"tok_e1__{head}" in P else "tok_e1__linear"
    builtin = "cellvit_builtin__fixed map"
    r = {"method": f"{name} / {head}", "f1": f3(y, P[m]), "ci": ci(B[m])}
    r["d_tok"] = (f3(y, P[m]) - f3(y, P[ref]), *ci(B[m] - B[ref])) if m != ref else None
    r["d_bi"] = (f3(y, P[m]) - f3(y, P[builtin]), *ci(B[m] - B[builtin])) if m != builtin else None
    rows.append(r)

fmt = lambda t: "–" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
lines = [f"CoNSeP test, 3-class macro-F1 (inflammatory, epithelial, spindle), {keep.sum()} nuclei, 14 tiles; "
         "95% CIs from 2000 tile-level bootstrap resamples.\n",
         "| Method | 3-class macro-F1 [95% CI] | Δ vs tok_e1 (same head) | Δ vs CellViT built-in |",
         "|---|---|---|---|"]
for r in sorted(rows, key=lambda r: -r["f1"]):
    lines.append(f"| {r['method']} | {r['f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {fmt(r['d_tok'])} | {fmt(r['d_bi'])} |")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
