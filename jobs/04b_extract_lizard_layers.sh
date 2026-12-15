#!/bin/bash
#SBATCH --job-name=cellvit-lizard
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=lizard_v2_%j.out
# Submit from the repo root. Quick test: sbatch --export=ALL,LIMIT=16,SPLITS=test jobs/04_extract_lizard.sh
source ./config.sh
export OMP_NUM_THREADS=8
source $CONDA_SH && conda activate $CELLVIT_ENV
python -u src/extract_lizard.py --ckpt $CKPT --data_dir $LIZARD_DIR \
  --outdir $FEAT_DIR/lizard_samh_v2 --figdir figures \
  --splits ${SPLITS:-test,val,train} ${LIMIT:+--limit $LIMIT}
