#!/bin/bash
#SBATCH --job-name=nucemb-lizard-heads
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-40G
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=lizard_layers_%j.out
# Submit from the repo root: sbatch jobs/05_train_heads_lizard.sh
source ./config.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source $CONDA_SH && conda activate $CELLVIT_ENV
python -u src/train_heads_lizard.py --feat_dir $FEAT_DIR/lizard_samh_v2 --resdir results/lizard_layers --figdir figures/lizard_layers \
  --pred_out $FEAT_DIR/lizard_samh_v2_test_predictions.npz
