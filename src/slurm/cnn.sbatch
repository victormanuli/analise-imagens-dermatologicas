#!/bin/bash
# Uso: sbatch src/slurm/cnn.sbatch <nivel> <seed> [args extras de sessao3_cnn]
#SBATCH --job-name=ham_cnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=logs/cnn_%x_%j.out
set -euo pipefail
cd ~/dermatologia
NIVEL=$1; SEED=$2; shift 2
~/dermatologia/.venv/bin/python -m src.sessao3_cnn --nivel "$NIVEL" --seed "$SEED" "$@"
