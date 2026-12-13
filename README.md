# Nucleus embeddings from a frozen CellViT: encoder tokens vs. decoder features

**Status: work in progress.** Environment and inference pipeline working; feature extraction next.

## Question
CellViT++ classifies nuclei from ViT encoder tokens (16×16 px ≈ 4 µm at 0.25 µm/px).
Small or crowded nuclei can share a token with neighbours of a different class, a limitation
the CellViT++ authors note themselves. Do features pooled from the higher-resolution
**decoder**, inside each predicted nucleus mask, give better nucleus-level classification?

## Approach
- Frozen CellViT-SAM-H (CellViT++ checkpoint); the segmentation model is not retrained.
- For every detected nucleus, pool: (a) encoder tokens as in CellViT++, (b) area-weighted tokens,
  (c) decoder features inside the mask, (d) decoder features downsampled to the token grid (control).
- Train identical lightweight classifiers on each; evaluate on CoNSeP (official split) with
  image-grouped CV, bootstrap CIs, few-shot curves, and a small/crowded-nuclei subgroup.

## Roadmap
- [x] Environment on a Slurm A100 cluster ([env/SETUP.md](env/SETUP.md))
- [x] Smoke test: CellViT-SAM-H whole-slide inference (37,932 cells, ~4 min)
- [ ] Inspect model; hook encoder and decoder
- [ ] Extract per-nucleus features on CoNSeP; match to ground truth
- [ ] Reproduce the CellViT++ token baseline
- [ ] Decoder-feature comparison, subgroup and few-shot analyses
- [ ] Figures and write-up

## Repository layout
`env/` setup notes and patches · `jobs/` Slurm scripts · `src/` code · `notebooks/` figures · `results/` small summary tables

## Acknowledgements and licences
Built on [CellViT++](https://github.com/TIO-IKIM/CellViT-plus-plus) (Hörst et al., 2025).
Model weights are not redistributed here; download them per the CellViT++ README and check its licence terms.
Data: CoNSeP (Graham et al., 2019).
