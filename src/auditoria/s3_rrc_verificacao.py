"""Verifica o RandomResizedCrop da CNN (correção do item 2 da A2): antes (v1) x depois (v2).
1) amostragem de 20.000 sorteios de get_params; 2) figura com as mesmas imagens e sementes. Só treino.
uso: python -m src.auditoria.s3_rrc_verificacao"""
import joblib, numpy as np, pandas as pd, torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms as T
from src import cnn, config

N = 20000
torch.manual_seed(0)
casos = {"v1 (antes): recorte sobre 224x299": Image.new("RGB", (299, 224)),
         "v2 (depois): recorte sobre o quadrado 224x224": Image.new("RGB", (224, 224))}
lin = []
for nome, im in casos.items():
    lados = []
    for _ in range(N):
        i, j, h, w = T.RandomResizedCrop.get_params(im, (0.7, 1.0), (1.0, 1.0))
        lados.append(h)
        assert h == w
    lados = np.array(lados)
    lin.append(dict(versao=nome, lado_medio=lados.mean(), lado_min=lados.min(), lado_max=lados.max(),
                    area_media_frac_do_224x224=(lados ** 2).mean() / 224 ** 2,
                    area_min_frac=(lados ** 2).min() / 224 ** 2,
                    zoom_medio=224 / lados.mean(), frac_sem_zoom_lado_224=(lados == 224).mean()))
res = pd.DataFrame(lin)
res.to_csv(config.RESULTADOS / "tabelas" / "cnn_rrc_verificacao.csv", index=False)
print(res.round(4).T.to_string())

tr = cnn.carregar_split("train")
arr = joblib.load(config.DATA / "processed/pkl/cnn_cache_train.pkl")["dados"]
v2 = cnn.transformacoes(True)
v1 = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(360),
                T.RandomResizedCrop(cnn.LADO, scale=(0.7, 1.0), ratio=(1.0, 1.0)),
                T.ColorJitter(brightness=0.1, contrast=0.1), T.ToTensor(), T.Normalize(cnn.MEDIA, cnn.DP)])
m, d = np.array(cnn.MEDIA)[:, None, None], np.array(cnn.DP)[:, None, None]
idx = np.random.default_rng(42).choice(len(tr), 4, replace=False)
fig, ax = plt.subplots(8, 5, figsize=(11, 17.5))
for r, k in enumerate(idx):
    for o, (nm, t) in enumerate((("v1", v1), ("v2", v2))):
        row = 2 * r + o
        ax[row, 0].imshow(arr[k]); ax[row, 0].set_title(f"original reduzida ({tr.dx[k]}) | {nm}", fontsize=8)
        for j in range(1, 5):
            torch.manual_seed(100 * r + j)           # mesma semente nas duas versões (flips/rotação iguais)
            x = (t(Image.fromarray(arr[k])).numpy() * d + m).clip(0, 1).transpose(1, 2, 0)
            ax[row, j].imshow(x); ax[row, j].set_title(f"{nm}: augmentation", fontsize=8)
for a in ax.ravel(): a.axis("off")
plt.suptitle("RandomResizedCrop: v1 (antes, linhas ímpares) x v2 (depois, linhas pares), mesmas sementes", fontsize=11)
plt.tight_layout()
plt.savefig(config.RESULTADOS / "figuras" / "cnn_rrc_antes_depois.png", dpi=70)
# figura padrão de augmentation (v2) para o notebook
fig, ax = plt.subplots(4, 5, figsize=(13, 10))
for i, k in enumerate(idx):
    ax[i, 0].imshow(arr[k]); ax[i, 0].set_title(f"original reduzida ({tr.dx[k]})", fontsize=8)
    for j in range(1, 5):
        x = (v2(Image.fromarray(arr[k])).numpy() * d + m).clip(0, 1).transpose(1, 2, 0)
        ax[i, j].imshow(x); ax[i, j].set_title("augmentation (v2)", fontsize=8)
for a in ax.ravel(): a.axis("off")
plt.suptitle("Augmentations de treino (224x224), versão v2"); plt.tight_layout()
plt.savefig(config.RESULTADOS / "figuras" / "cnn_augmentation_amostra.png", dpi=80)
