#!/bin/bash
# Sessão 4: inferência no teste na Tesla T4 (GPU de referência), 16 CPUs, 1 GPU. Uso: sbatch src/slurm/teste.sbatch
#SBATCH --job-name=ham_teste
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=logs/teste_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python -m src.sessao4_teste
