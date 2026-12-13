#!/bin/bash
#SBATCH --job-name=cellvit-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=smoke_%j.out
# Submit from the repo root: sbatch jobs/00_smoke.sh
source ./config.sh
source $CONDA_SH && conda activate $CELLVIT_ENV
nvidia-smi
python -c "import torch, cupy as cp; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('cupy ok', int((cp.arange(10)*2+1).sum()))"
cd $CELLVIT_REPO
python3 ./cellvit/detect_cells.py --model $CKPT --outdir $OUT_DIR/smoke \
  process_wsi --wsi_path ./test_database/x40_svs/JP2K-33003-2.svs
