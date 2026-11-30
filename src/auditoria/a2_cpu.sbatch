#!/bin/bash
#SBATCH --job-name=a2_cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/a2_cpu_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python src/auditoria/a2_metricas.py
