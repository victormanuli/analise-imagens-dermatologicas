"""Painel de inspeção visual das augmentations de treino (seção 16, item 4). Só treino."""
import joblib, numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import cnn, config

tr = cnn.carregar_split("train")
arr = joblib.load(config.DATA / "processed/pkl/cnn_cache_train.pkl")["dados"]
t = cnn.transformacoes(True)
rng = np.random.default_rng(42)
idx = rng.choice(len(tr), 4, replace=False)
fig, ax = plt.subplots(4, 5, figsize=(13, 10))
m, d = np.array(cnn.MEDIA)[:, None, None], np.array(cnn.DP)[:, None, None]
for i, k in enumerate(idx):
    ax[i, 0].imshow(arr[k]); ax[i, 0].set_title(f"original reduzida ({tr.dx[k]})", fontsize=8)
    for j in range(1, 5):
        x = (t(Image.fromarray(arr[k])).numpy() * d + m).clip(0, 1).transpose(1, 2, 0)
        ax[i, j].imshow(x); ax[i, j].set_title("augmentation", fontsize=8)
for a in ax.ravel(): a.axis("off")
plt.suptitle("Augmentations de treino (224x224)"); plt.tight_layout()
plt.savefig(config.RESULTADOS / "figuras" / "cnn_augmentation_amostra.png", dpi=80)
