#!/bin/bash
# Sessão 4: métricas, bootstrap, testes e figuras a partir de results/predicoes/ (CPU, 16 CPUs).
#SBATCH --job-name=ham_aval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/avaliacao_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.sessao4_avaliacao "$@"
