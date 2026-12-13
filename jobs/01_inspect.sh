#!/bin/bash
#SBATCH --job-name=cellvit-inspect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=inspect_%j.out
# Submit from the repo root: sbatch jobs/01_inspect.sh
source ./config.sh
source $CONDA_SH && conda activate $CELLVIT_ENV
python src/inspect_model.py --ckpt $CKPT \
  --wsi $CELLVIT_REPO/test_database/x40_svs/JP2K-33003-2.svs \
  --outdir results --figdir figures
