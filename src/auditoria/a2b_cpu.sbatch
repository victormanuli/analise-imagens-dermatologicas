#!/bin/bash
#SBATCH --job-name=a2b_cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --output=logs/a2b_cpu_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python src/auditoria/a2b_cpu.py
