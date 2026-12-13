# Environment setup (Slurm cluster, A100 40 GB)

CellViT++ commit: see `CELLVIT_COMMIT.txt`. Python 3.10, PyTorch 2.2.2 + CUDA 12.1 wheels.
The repo's full conda environment file did not solve in reasonable time on our cluster,
so the env is built from a minimal conda base plus pip.

```bash
conda create -y -p $CELLVIT_ENV python=3.10
conda activate $CELLVIT_ENV
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r $CELLVIT_REPO/requirements.txt
pip install --no-cache-dir "numpy==1.23.5" "scikit-learn>=1.3,<1.4" "scipy<1.12" \
    "numba==0.58.1" "llvmlite==0.41.1" "pyarrow<16" "cupy-cuda12x==13.*" cucim-cu12 \
    "sentry-sdk<2" ujson gdown
conda install -y -c conda-forge --freeze-installed libvips openslide
```

## Fixes needed on our cluster
1. **Shared libraries not found** (`libopenslide`, `libnvrtc.so.12`): copy `env/libpath.sh`
   to `$CELLVIT_ENV/etc/conda/activate.d/` so the env's `lib/` and the pip-installed
   NVIDIA libraries are on `LD_LIBRARY_PATH` at activation.
2. **Ray deadlock under Slurm**: CellViT++ sizes Ray from `os.cpu_count()` (all node cores)
   and reserves 8 CPUs per post-processing worker. Apply `env/cellvit_slurm_ray.patch`
   (`git apply` inside the CellViT++ repo) and request at least 16 CPUs.

## Smoke test
`jobs/00_smoke.sh` runs CellViT-SAM-H on the OpenSlide sample slide `JP2K-33003-2.svs`.
On one A100-40GB: ~4 min inference, 37,932 cells detected.
