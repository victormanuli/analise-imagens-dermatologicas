#!/bin/bash
# Refaz a busca do SVM pelo critério argmax(prob) e depois o resumo por lesão, o relatório e a comparação.
#SBATCH --job-name=ham_svm
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=logs/svm_busca_%j.out
set -euo pipefail
cd ~/dermatologia
PY=~/dermatologia/.venv/bin/python
$PY -m src.sessao2_modelos
$PY -m src.sessao2_resumo_lesao
$PY -m src.relatorio_classico_val
$PY -m src.sessao3_comparacao
