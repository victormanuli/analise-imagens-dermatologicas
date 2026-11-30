#!/bin/bash
# Uso: sbatch src/slurm/cpu_modulo.sbatch <modulo python> [args]   (job pequeno de CPU)
#SBATCH --job-name=ham_cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/cpu_%x_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m "$@"
