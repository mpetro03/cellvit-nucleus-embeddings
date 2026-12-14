#!/bin/bash
#SBATCH --job-name=nucemb-heads
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=heads_%j.out
# Submit from the repo root: sbatch jobs/03_train_heads.sh
source ./config.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source $CONDA_SH && conda activate $CELLVIT_ENV
python -u src/train_heads.py --feat_dir $FEAT_DIR/consep_samh --resdir results \
  --pred_out $FEAT_DIR/consep_samh_test_predictions.npz
