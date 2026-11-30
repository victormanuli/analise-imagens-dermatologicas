#!/bin/bash
#SBATCH --job-name=ham_clas
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/modelos_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.sessao2_modelos
