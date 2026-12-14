# Nucleus embeddings from a frozen CellViT: encoder tokens vs. decoder features

CellViT++ classifies nuclei by pooling ViT **encoder tokens** (16×16 px ≈ 4 µm at 0.25 µm/px)
over each detected nucleus and training a small head on top. This project asks whether the
**decoder** of the same frozen model, which works at full pixel resolution, carries better
nucleus-level cell-type information, and how both compare with CellViT's own type head,
on two datasets: **CoNSeP** (classes that match CellViT's training classes) and **Lizard**
(immune subtypes CellViT never learned).

## Summary
CellViT's decoder features are **specialised**:
- On **CoNSeP**, whose classes map onto CellViT's PanNuke training classes, decoder features
  beat the encoder tokens used by CellViT++ (+0.034 macro-F1, 95% CI +0.020 to +0.050) and
  match CellViT's zero-shot type head.
- On **Lizard's new cell types** (plasma cells, eosinophils, neutrophils vs lymphocytes),
  decoder features collapse to the level of the zero-shot head (6-class macro-F1 0.37), while
  encoder tokens generalise far better (0.57–0.60).
- A simple **area-weighted token pooling** improves the CellViT++ method on **both** datasets
  (CoNSeP +0.013, Lizard +0.028 to +0.031), and **combining tokens with decoder features** is
  best or tied-best on both.

The decoder's type branch was trained to output exactly CellViT's 5 PanNuke classes, so its
features keep what those classes need and lose finer distinctions (e.g. between immune
subtypes). The encoder tokens are less specialised: slightly worse on matching classes,
much better on new ones.

![Few-shot curves on Lizard](figures/lizard_fewshot.png)

## Method
- **Model:** CellViT-SAM-H (CellViT++ checkpoint), frozen. Never trained or fine-tuned on CoNSeP or Lizard.
- **Nuclei:** HoVer-Net post-processing (as in CellViT); predicted nuclei matched 1:1 to ground
  truth by centroid (≤ 12 px at 0.25 µm/px, Hungarian). All feature types are evaluated on the
  **same** matched nuclei.
- **Features pooled per nucleus** (all from one forward pass):
  - `tok_e1`: encoder tokens, unweighted mean over tokens the nucleus touches (**CellViT++ method, baseline**)
  - `tok_e2`: same tokens, weighted by the nucleus's pixel count in each token (**this project**)
  - `dec_nt_*`: type-branch decoder at full, 1/2, 1/4, 1/8 resolution, mean inside the mask (**this project**)
  - `dec_nt_head`: input to the type head (type branch + shared raw-image features)
  - `dec_nt_ds`: full-resolution decoder features averaged to the token grid (**resolution control**)
  - `dec_np_full`: nucleus/background branch (trained for shape, not type; negative control)
  - CellViT's own type probabilities (**zero-shot baseline**, PanNuke → target class map)
- **Baselines:** CellViT's built-in type head (from the original CellViT, included in the
  CellViT++ checkpoint; zero-shot on both datasets), and the CellViT++ token pooling
  (re-implemented here and trained with the same heads as every other feature type, rather
  than using their released classifier).
- **Heads:** identical linear probe and 1-hidden-layer MLP (CellViT++-style) on frozen features,
  class-weighted loss, 5 seeds averaged.
- **Statistics:** 95% CIs and paired differences from tile- (CoNSeP) or patch-level (Lizard) bootstrap.

## Results 1: CoNSeP (classes that match CellViT's training classes)
- **Data:** official split, 27 train / 14 test tiles at 0.25 µm/px; tiles resized 1000 → 1024 px;
  4 merged classes. Epochs chosen by 5-fold CV grouped by tile.
- **Detection (test):** precision 0.859, recall 0.819, F1 0.839 (centroid matching).
- **Main metric:** macro-F1 over inflammatory, epithelial, spindle (6,821 test nuclei). "Misc" is
  reported separately: 76% of test misc nuclei come from one tile (`test_11`).

| Features (linear probe unless noted) | Dim | Macro-F1 [95% CI] | Δ vs CellViT++ tokens | Δ vs CellViT built-in |
|---|---|---|---|---|
| Baseline: CellViT built-in type head (zero-shot) | – | **0.914** [0.896, 0.932] | +0.035 [+0.023, +0.050] | – |
| Type decoder, full resolution (`dec_nt_full`) | 64 | **0.913** [0.896, 0.928] | **+0.034** [+0.020, +0.050] | −0.002 [−0.007, +0.003] |
| Type decoder, 1/2 resolution | 128 | 0.912 [0.894, 0.928] | +0.033 [+0.020, +0.045] | −0.003 [−0.008, +0.000] |
| Area-weighted tokens + decoder head | 1408 | 0.909 [0.888, 0.925] | +0.029 [+0.018, +0.039] | −0.006 [−0.018, −0.001] |
| Type-head input (`dec_nt_head`) | 128 | 0.900 [0.880, 0.917] | +0.021 [+0.008, +0.033] | −0.014 [−0.023, −0.009] |
| Type decoder, 1/8 resolution | 512 | 0.894 [0.871, 0.914] | +0.015 [+0.009, +0.020] | −0.021 [−0.034, −0.012] |
| Area-weighted tokens (`tok_e2`) | 1280 | 0.892 [0.869, 0.913] | +0.013 [+0.005, +0.019] | −0.022 [−0.035, −0.014] |
| Full-res decoder → token grid (control) | 64 | 0.892 [0.868, 0.905] | +0.013 [−0.008, +0.026] | −0.023 [−0.038, −0.016] |
| Type decoder, 1/4 resolution | 256 | 0.885 [0.851, 0.905] | +0.006 [−0.014, +0.017] | −0.030 [−0.058, −0.019] |
| **Baseline: CellViT++ tokens (`tok_e1`)** | 1280 | 0.879 [0.852, 0.904] | – | −0.035 [−0.050, −0.023] |
| Baseline: CellViT++ tokens, MLP head | 1280 | 0.885 [0.862, 0.909] | – | −0.030 [−0.038, −0.020] |
| Nucleus/background decoder | 64 | 0.538 [0.449, 0.580] | −0.341 [−0.422, −0.297] | −0.377 [−0.459, −0.335] |

**CoNSeP findings**
- Decoder features beat CellViT++ tokens (+0.034) and match the zero-shot built-in head, which
  never saw CoNSeP labels and is itself a trained read-out of these decoder features.
- Resolution matters within the decoder: averaging to the token grid drops 0.913 → 0.892.
- The gain is mostly fewer inflammatory nuclei mistaken for spindle cells (249 → 165 errors,
  CellViT++ tokens → decoder features; built-in head: 236).
- The token-sharing hypothesis is not supported: nuclei sharing tokens with neighbours are
  not classified worse by tokens.

Full tables: [`results/consep_3class.md`](results/consep_3class.md), [`results/consep_heads.md`](results/consep_heads.md).

## Results 2: Lizard (new cell types)
- **Data:** Lizard with mitosis labels ([csmp-hub/lizard-mitosis](https://huggingface.co/datasets/csmp-hub/lizard-mitosis)),
  4,981 patches of 256 px at 0.5 µm/px, upscaled to 512 px (0.25 µm/px) for CellViT. Six classes:
  neutrophil, epithelial, lymphocyte, plasma, eosinophil, connective (mitosis excluded).
  Nuclei touching the patch border excluded.
- **Splits:** train subsampled per class to 56,997 nuclei (all neutrophils and eosinophils kept);
  val (14,715) used only to choose epochs; **test complete: 84,969 nuclei in 694 patches**.
- **Detection (test):** precision 0.789, recall 0.859, F1 0.823.
- **Built-in head mapping:** neoplastic/epithelial → epithelial, connective → connective,
  inflammatory/dead → lymphocyte. By design it cannot output plasma, eosinophil or neutrophil.

| Features | Head | Dim | 6-class macro-F1 [95% CI] | Δ vs CellViT++ tokens | Immune subtypes (lym/pla/eos) | Merged 3-class | Δ merged vs built-in |
|---|---|---|---|---|---|---|---|
| Area-weighted tokens + decoder | MLP | 1344 | **0.603** [0.591, 0.616] | +0.034 [+0.026, +0.042] | **0.565** [0.549, 0.582] | 0.877 | +0.124 [+0.115, +0.134] |
| Area-weighted tokens (`tok_e2`) | MLP | 1280 | 0.598 [0.584, 0.611] | +0.028 [+0.021, +0.036] | 0.560 [0.543, 0.576] | 0.870 | +0.117 [+0.108, +0.126] |
| **Baseline: CellViT++ tokens (`tok_e1`)** | MLP | 1280 | 0.569 [0.557, 0.582] | – | 0.522 [0.507, 0.539] | 0.845 | +0.092 [+0.083, +0.102] |
| Area-weighted tokens + decoder | linear | 1344 | 0.553 [0.544, 0.563] | +0.036 [+0.031, +0.041] | 0.488 [0.474, 0.503] | **0.879** | +0.126 [+0.117, +0.136] |
| Area-weighted tokens (`tok_e2`) | linear | 1280 | 0.548 [0.539, 0.557] | +0.031 [+0.026, +0.035] | 0.487 [0.474, 0.502] | 0.869 | +0.117 [+0.107, +0.127] |
| **Baseline: CellViT++ tokens (`tok_e1`)** | linear | 1280 | 0.517 [0.509, 0.526] | – | 0.443 [0.430, 0.458] | 0.848 | +0.095 [+0.085, +0.106] |
| Type decoder, 1/2 resolution | MLP | 128 | 0.411 [0.403, 0.419] | −0.158 [−0.170, −0.145] | 0.274 [0.261, 0.288] | 0.822 | +0.069 [+0.061, +0.078] |
| Type decoder, full resolution | linear | 64 | 0.373 [0.365, 0.381] | −0.144 [−0.153, −0.136] | 0.197 [0.182, 0.211] | 0.818 | +0.065 [+0.059, +0.072] |
| Baseline: CellViT built-in type head (zero-shot) | – | 5 | 0.369 [0.363, 0.375] | −0.148 [−0.157, −0.138] | 0.217 [0.208, 0.226] | 0.753 | – |
| Full-res decoder → token grid (control) | linear | 64 | 0.359 [0.351, 0.366] | −0.158 [−0.167, −0.150] | 0.178 [0.165, 0.192] | 0.805 | +0.052 [+0.046, +0.059] |

"Merged 3-class" = epithelial / connective / all immune cells, the classes the built-in head can express.

| Per-class F1 (test) | Plasma | Eosinophil | Lymphocyte | Neutrophil |
|---|---|---|---|---|
| Area-weighted tokens + decoder (MLP) | 0.414 | **0.501** | **0.779** | 0.181 |
| CellViT++ tokens (MLP) | 0.392 | 0.423 | 0.750 | 0.176 |
| Type decoder, full res (linear) | 0.173 | 0.066 | 0.351 | 0.017 |
| CellViT built-in head | 0.000 | 0.000 | 0.651 | 0.000 |

**Few-shot linear probes** (6-class macro-F1 on the full test set, mean of 5 random draws):

| Labelled nuclei per class | 5 | 10 | 25 | 50 | 100 | 250 | 1000 |
|---|---|---|---|---|---|---|---|
| Area-weighted tokens (`tok_e2`) | 0.307 | 0.342 | 0.429 | 0.416 | 0.481 | **0.498** | 0.485 |
| CellViT++ tokens (`tok_e1`) | 0.320 | 0.346 | 0.367 | 0.411 | 0.452 | 0.447 | 0.460 |
| Type decoder, 1/2 resolution | 0.337 | 0.340 | 0.361 | 0.375 | 0.369 | 0.379 | 0.382 |
| Type decoder, full resolution | 0.306 | 0.352 | 0.363 | 0.352 | 0.361 | 0.372 | 0.368 |
| Built-in probabilities | 0.253 | 0.260 | 0.244 | 0.256 | 0.362 | 0.373 | 0.371 |

**Lizard findings**
- For new cell types, encoder tokens generalise and decoder features do not: decoder features
  score at the zero-shot head's level (6-class 0.37) and barely separate plasma cells (F1 0.17)
  or eosinophils (0.07).
- Area-weighted pooling improves CellViT++ tokens again: +0.028 [+0.021, +0.036] (MLP),
  +0.031 [+0.026, +0.035] (linear).
- With target labels, every learned head beats the zero-shot head on the merged classes
  (+0.05 to +0.13), unlike on CoNSeP.
- Few-shot: tokens keep improving with more labels; decoder features plateau near 0.37 from
  about 25 labels per class, the same ceiling as the built-in probabilities.

Full tables: [`results/lizard_heads.md`](results/lizard_heads.md), [`results/lizard_fewshot.csv`](results/lizard_fewshot.csv).

## Caveats
- One backbone (SAM-H); CoNSeP test set is small (14 tiles, one centre).
- Only matched nuclei are classified; detection errors are shared by all methods. Detection F1
  uses centroid matching, so it is not directly comparable with published IoU-based (PQ) numbers.
- CoNSeP "misc" depends almost entirely on one test tile.
- Lizard: patches from the same source image cannot be grouped (no IDs), so patch-level CIs
  are likely too narrow. Only large differences (e.g. tokens vs decoder, about 0.2) should be
  read as firm. Lizard includes images derived from PanNuke (CellViT's training data); an audit
  found no exact matches, but partial overlap cannot be ruled out. Training data were
  class-balanced by subsampling while the test set keeps Lizard's natural imbalance, which
  lowers rare-class precision (neutrophil F1 ≤ 0.18 for all methods; only 147 test neutrophils).
- Few-shot points use 5 random draws; read trends, not single points.

## Roadmap
- [x] Environment on a Slurm A100 cluster ([env/SETUP.md](env/SETUP.md))
- [x] Smoke test and model inspection
- [x] CoNSeP: feature extraction, heads, bootstrap CIs, resolution control, token-sharing subgroup
- [x] Lizard: feature extraction, heads, immune-subtype metrics, few-shot curves
- [ ] CellViT++'s released CoNSeP classifier as an additional baseline
- [ ] Lower-resolution decoder layers (1/8, 1/4) on Lizard: is specialisation a gradient through the decoder?
- [ ] Second backbone (e.g. CellViT-Virchow)

## Reproduce
```bash
cp config.example.sh config.sh             # edit paths
sbatch jobs/00_smoke.sh                    # environment check (see env/SETUP.md)
sbatch jobs/02_extract_consep.sh           # CoNSeP per-nucleus features (GPU, ~5 min)
sbatch jobs/03_train_heads.sh              # CoNSeP heads + bootstrap (GPU, ~15 min)
python src/summarize_3class.py $FEAT_DIR/consep_samh_test_predictions.npz results/consep_3class.md
sbatch jobs/04_extract_lizard.sh           # Lizard features (GPU, ~30 min; set SPLITS to run splits separately)
sbatch jobs/05_train_heads_lizard.sh       # Lizard heads, bootstrap, few-shot (GPU, ~30 min)
```

## Repository layout
`env/` setup notes and patches · `jobs/` Slurm scripts · `src/` code · `results/` summary tables · `figures/` QC and result figures

## Acknowledgements and licences
Built on [CellViT++](https://github.com/TIO-IKIM/CellViT-plus-plus) (Hörst et al., 2025).
Model weights are not redistributed; download them per the CellViT++ README and check its licence terms.
Data: CoNSeP (Graham et al., 2019); Lizard (Graham et al., 2021; CC BY-NC-SA 4.0), mitosis-labelled
version via [csmp-hub/lizard-mitosis](https://huggingface.co/datasets/csmp-hub/lizard-mitosis).
