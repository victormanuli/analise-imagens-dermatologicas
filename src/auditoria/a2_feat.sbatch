#!/bin/bash
#SBATCH --job-name=a2_feat
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/a2_feat_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python src/auditoria/a2_features.py
