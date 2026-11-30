#!/bin/bash
#SBATCH --job-name=a2b_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/a2b_gpu_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python src/auditoria/a2b_gpu.py
