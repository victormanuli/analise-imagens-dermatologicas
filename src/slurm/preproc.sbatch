#!/bin/bash
#SBATCH --job-name=ham_preproc
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --output=logs/preproc_%j.out
# uso: sbatch src/slurm/preproc.sbatch <destino> [limite]
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.preprocessamento data/raw/images "$1" 16 ${2:-}
