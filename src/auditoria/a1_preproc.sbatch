#!/bin/bash
#SBATCH --job-name=a1_preproc
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=logs/a1_preproc_%j.out
cd ~/dermatologia
~/dermatologia/.venv/bin/python -I src/auditoria/a1_preproc.py 200 8
