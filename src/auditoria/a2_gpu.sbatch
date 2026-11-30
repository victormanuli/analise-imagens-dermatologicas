#!/bin/bash
#SBATCH --job-name=a2_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/a2_gpu_%j.out
set -euo pipefail
cd ~/dermatologia
~/dermatologia/.venv/bin/python src/auditoria/a2_cnn.py
