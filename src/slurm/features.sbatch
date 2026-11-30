#!/bin/bash
#SBATCH --job-name=ham_feat
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/features_%j.out
# uso: sbatch src/slurm/features.sbatch <limite|0> <canal L|B> <saida_csv>
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.sessao2_features 16 "$1" "$2" "$3"
