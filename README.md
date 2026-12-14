# Nucleus embeddings from a frozen CellViT: encoder tokens vs. decoder features

CellViT++ classifies nuclei by pooling ViT **encoder tokens** (16×16 px ≈ 4 µm at 0.25 µm/px)
over each detected nucleus and training a small head on top. This project asks whether the
**decoder** of the same frozen model, which works at full pixel resolution, carries better
nucleus-level cell-type information, and how both compare with CellViT's own type head.

**Short answer (CoNSeP):** decoder features beat the encoder tokens CellViT++ uses
(+0.034 macro-F1, 95% CI +0.020 to +0.050), but they only *match*, not beat, CellViT's
built-in type head. On classes that map onto CellViT's training classes, the type
information already lives in the decoder. Tokens or new heads should earn their place on
**cell types the built-in head cannot output**, which is the next experiment (Lizard).

## Setup
- **Model:** CellViT-SAM-H (CellViT++ checkpoint), frozen. No retraining of segmentation.
- **Data:** CoNSeP, official split (27 train / 14 test tiles, 0.25 µm/px), tiles resized
  1000 → 1024 px for the model, outputs resized back. Labels merged into the standard
  4 classes (misc, inflammatory, epithelial, spindle).
- **Nuclei:** HoVer-Net post-processing (as in CellViT). Predicted nuclei matched 1:1 to
  ground truth by centroid (≤ 12 px, Hungarian). Test detection: precision 0.859,
  recall 0.819, F1 0.839. Every feature type is evaluated on the **same** matched nuclei
  (13,062 train, 7,191 test).
- **Features pooled per nucleus:**
  - `tok_e1`: encoder tokens, unweighted mean over tokens the nucleus touches (CellViT++ method)
  - `tok_e2`: same tokens, weighted by the nucleus's pixel count in each token
  - `dec_nt_*`: type-branch decoder at full, 1/2, 1/4, 1/8 resolution, mean inside the mask
  - `dec_nt_head`: input to the type head (type branch + shared raw-image features)
  - `dec_nt_ds`: full-resolution decoder features averaged to the 16-px token grid (**resolution control**)
  - `dec_np_full`: nucleus/background branch (trained for shape, not type)
  - CellViT's own type probabilities (built-in baseline, PanNuke → CoNSeP class map)
- **Heads:** identical linear probe and 1-hidden-layer MLP (CellViT++-style), epochs chosen
  by 5-fold CV grouped by tile, 5 seeds averaged.
- **Statistics:** 95% CIs and paired differences from 2,000 tile-level bootstrap resamples.

## Results (CoNSeP test, 3-class macro-F1)
Main metric: macro-F1 over inflammatory, epithelial and spindle (6,821 nuclei).
"Misc" is reported separately, because 76% of test misc nuclei come from a single tile
(`test_11`), which makes 4-class confidence intervals unstable. Linear probe unless noted.

| Features | Dim | Macro-F1 [95% CI] | Δ vs CellViT++ tokens | Δ vs CellViT built-in |
|---|---|---|---|---|
| CellViT built-in type head (no CoNSeP training) | – | **0.914** [0.896, 0.932] | +0.035 [+0.023, +0.050] | – |
| Type decoder, full resolution (`dec_nt_full`) | 64 | **0.913** [0.896, 0.928] | **+0.034** [+0.020, +0.050] | −0.002 [−0.007, +0.003] |
| Type decoder, 1/2 resolution | 128 | 0.912 [0.894, 0.928] | +0.033 [+0.020, +0.045] | −0.003 [−0.008, +0.000] |
| Area-weighted tokens + decoder head | 1408 | 0.909 [0.888, 0.925] | +0.029 [+0.018, +0.039] | −0.006 [−0.018, −0.001] |
| Type-head input (`dec_nt_head`) | 128 | 0.900 [0.880, 0.917] | +0.021 [+0.008, +0.033] | −0.014 [−0.023, −0.009] |
| Type decoder, 1/8 resolution | 512 | 0.894 [0.871, 0.914] | +0.015 [+0.009, +0.020] | −0.021 [−0.034, −0.012] |
| Area-weighted tokens (`tok_e2`) | 1280 | 0.892 [0.869, 0.913] | +0.013 [+0.005, +0.019] | −0.022 [−0.035, −0.014] |
| Full-res decoder → token grid (control) | 64 | 0.892 [0.868, 0.905] | +0.013 [−0.008, +0.026] | −0.023 [−0.038, −0.016] |
| Type decoder, 1/4 resolution | 256 | 0.885 [0.851, 0.905] | +0.006 [−0.014, +0.017] | −0.030 [−0.058, −0.019] |
| **CellViT++ tokens (`tok_e1`)** | 1280 | 0.879 [0.852, 0.904] | – | −0.035 [−0.050, −0.023] |
| CellViT++ tokens, MLP head | 1280 | 0.885 [0.862, 0.909] | – | −0.030 [−0.038, −0.020] |
| Nucleus/background decoder | 64 | 0.538 [0.449, 0.580] | −0.341 [−0.422, −0.297] | −0.377 [−0.459, −0.335] |

Full tables: [`results/consep_3class.md`](results/consep_3class.md) (all heads) and
[`results/consep_heads.md`](results/consep_heads.md) (4-class, per-class F1, token-sharing subgroups).

### Findings
1. **The decoder holds more cell-type information than the encoder tokens.** A 64-dim linear
   probe on full-resolution type-decoder features beats the 1280-dim CellViT++ token
   embedding by +0.034 [+0.020, +0.050].
2. **It matches, but does not beat, CellViT's own type head**, which never saw CoNSeP labels (trained on PanNuke only; zero-shot here) and is itself a trained
   read-out of these decoder features. Recalibrating the built-in probabilities adds nothing.
3. **Resolution matters.** Averaging the same decoder features to the 16-px token grid drops
   the score from 0.913 to 0.892 and removes their significant advantage over tokens.
4. **A cheap improvement to CellViT++:** weighting tokens by the nucleus's pixel overlap
   (`tok_e2`) beats their unweighted pooling, +0.013 [+0.005, +0.019] (linear),
   +0.014 [+0.004, +0.020] (MLP).
5. **Decoder features are already near-linear class read-outs:** a linear probe does as well
   as or better than the MLP on them, while tokens benefit from the MLP.
6. **Where the gain comes from:** fewer inflammatory nuclei mistaken for spindle cells.

   | Errors (test) | CellViT++ tokens | Type decoder (full res) | CellViT built-in |
   |---|---|---|---|
   | Inflammatory → spindle | 249 | **165** | 236 |
   | Spindle → inflammatory | 252 | 199 | **132** |

7. **The token-sharing hypothesis is not supported.** Nuclei whose tokens overlap other nuclei
   are not classified worse by tokens (high vs low sharing: 0.854 vs 0.842, 4-class), and the
   decoder's advantage is not concentrated there.

### Caveats
- One dataset (CoNSeP, 14 test tiles from one centre); one backbone (SAM-H).
- Only matched nuclei are classified (about 82% of test nuclei); detection errors are shared by all methods.
- "Misc" depends almost entirely on one test tile; its F1 should not be over-interpreted.
- Detection F1 uses centroid matching (≤ 12 px), not the IoU-based matching behind
  panoptic-quality metrics, so it is not directly comparable with published mPQ/F1 numbers.

## Roadmap
- [x] Environment on a Slurm A100 cluster ([env/SETUP.md](env/SETUP.md))
- [x] Smoke test: CellViT-SAM-H whole-slide inference (37,932 cells, ~4 min)
- [x] Model inspection: hidden-feature shapes ([results/model_inspection.json](results/model_inspection.json))
- [x] Per-nucleus feature extraction on CoNSeP (`src/extract_features.py`)
- [x] Heads, bootstrap CIs, resolution control, token-sharing subgroup (`src/train_heads.py`, `src/summarize_3class.py`)
- [ ] **Lizard:** cell types absent from CellViT's training (plasma cells, eosinophils, neutrophils)
- [ ] Few-shot curves (1 → 15 CoNSeP training tiles)
- [ ] Figures

## Reproduce
```bash
cp config.example.sh config.sh             # edit paths
sbatch jobs/00_smoke.sh                    # environment check (see env/SETUP.md)
sbatch jobs/02_extract_consep.sh           # per-nucleus features (GPU, ~5 min)
sbatch jobs/03_train_heads.sh              # heads + bootstrap (GPU, ~15 min)
python src/summarize_3class.py $FEAT_DIR/consep_samh_test_predictions.npz results/consep_3class.md
```

## Repository layout
`env/` setup notes and patches · `jobs/` Slurm scripts · `src/` code · `results/` summary tables · `figures/` QC and result figures

## Acknowledgements and licences
Built on [CellViT++](https://github.com/TIO-IKIM/CellViT-plus-plus) (Hörst et al., 2025).
Model weights are not redistributed; download them per the CellViT++ README and check its licence terms.
Data: CoNSeP (Graham et al., 2019).
