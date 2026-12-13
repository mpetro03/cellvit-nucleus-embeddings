#!/bin/bash
#SBATCH --job-name=cellvit-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=extract_%j.out
# Submit from the repo root. Quick test on 2 tiles:  sbatch --export=ALL,LIMIT=2 jobs/02_extract_consep.sh
source ./config.sh
source $CONDA_SH && conda activate $CELLVIT_ENV
python src/extract_features.py --ckpt $CKPT \
  --consep_dir $DATA_DIR/CoNSeP --outdir $FEAT_DIR/consep_samh --figdir figures \
  ${LIMIT:+--limit $LIMIT}
