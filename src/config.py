"""Configuração central do projeto. Todo n_jobs / num_workers / #SBATCH lê daqui."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
RESULTADOS = RAIZ / "results"

# Orçamento no Heisenberg (CLAUDE.md, seção 1): metade do que a conta students2025 permite.
MAX_CPUS = 16
MAX_GPUS = 1
NUM_WORKERS = MAX_CPUS // 2  # DataLoader: deixa CPUs para o processo principal e o sistema

# GPU de treino e de inferência (seção 9.2): a reavaliação em outra GPU muda a BACC em até 0,003 (A2). Até 17/11 a referência era a RTX 4090 (CNN v1); desde o retreino v2 é a Tesla T4 (4090 ocupadas, 3060 ocupada por outro usuário).
GPU_ESPERADA = "T4"
GPU_SLURM = "gpu:t4:1"   # valor de --gres nos scripts .sbatch de GPU

SEMENTE_DIVISAO = 42
SEMENTES_CNN = (42, 43, 44)

# Divisão (seção 6.1): 20 folds; 0-2 teste, 3-5 validação, 6-19 treino
N_FOLDS = 20
FOLDS_TESTE = (0, 1, 2)
FOLDS_VAL = (3, 4, 5)

# Pré-processamento (seção 7)
LARGURA, ALTURA = 600, 450
