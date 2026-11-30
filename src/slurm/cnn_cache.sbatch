#!/bin/bash
#SBATCH --job-name=ham_cache
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/cnn_cache_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.sessao3_cnn --cache
