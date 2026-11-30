"""Auditoria A2 (GPU, 1 GPU): (1) reavalia os 9 checkpoints *_melhor.pt na validação e compara com as predições salvas;
(2) confere configuração do treino (otimizador, pesos de classe, meta do checkpoint); (3) mede o efeito real do
RandomResizedCrop(scale 0,7–1,0, ratio 1) sobre a imagem 224x299 do cache. Só val/train; teste não é aberto."""
import sys, numpy as np, pandas as pd, torch, hashlib
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from src import cnn, config
from sklearn.metrics import balanced_accuracy_score as bacc
from torch.utils.data import DataLoader
import torchvision.transforms as T
va = cnn.carregar_split("val"); tr = cnn.carregar_split("train")
arr = cnn.cache_imagens("val", va)
dev = torch.device("cuda"); print(torch.__version__, torch.cuda.get_device_name(0), "GPUs visíveis:", torch.cuda.device_count())
for n in (1, 2, 3):
    mapa, nomes = cnn.NIVEIS[n]; y = va.dx.map(mapa).values
    for s in (42, 43, 44):
        ck = torch.load(R/f"models/cnn_nivel{n}_seed{s}_melhor.pt", map_location=dev, weights_only=False)
        m = cnn.criar_modelo(len(nomes)).to(dev); m.load_state_dict(ck["modelo"])
        dl = DataLoader(cnn.DS(arr, y, False), batch_size=64, shuffle=False, num_workers=4)
        p = cnn.prever(m, dl, dev)
        sv = pd.read_csv(R/f"results/predicoes/cnn_nivel{n}_seed{s}_val.csv")
        pc = sv[[c for c in sv.columns if c.startswith("prob_")]].values
        hp = ck["meta"]["hp"]
        print(f"n{n} s{s}: BACC reavaliada {bacc(y, p.argmax(1)):.4f} | salva {bacc(sv.y_true, sv.y_pred):.4f} | max|dprob| {np.abs(p-pc).max():.1e} "
              f"| época {ck['epoca']} | pesos {ck['meta']['pesos']} | wd {hp['weight_decay']} lr {hp['lr_cabeca']}/{hp['lr_rede']} bs {hp['batch']} pac {hp['paciencia']} max {hp['epocas_max']}")
# pesos de classe
for n in (1, 2, 3):
    ytr = tr.dx.map(cnn.NIVEIS[n][0]).values; w = cnn.pesos_classe(ytr, len(cnn.NIVEIS[n][1]))
    print(f"pesos nível {n}:", np.round(w, 3).tolist(), "média", w.mean().round(3), "razão máx/mín", (w.max()/w.min()).round(2))
# RandomResizedCrop efetivo no cache (224x299), ratio=(1,1), scale=(0.7,1)
h, w_ = 224, 299
torch.manual_seed(0)
sides, fallback = [], 0
for _ in range(20000):
    i, j, hh, ww = T.RandomResizedCrop.get_params(torch.zeros(3, h, w_), scale=(0.7, 1.0), ratio=(1.0, 1.0))
    sides.append((hh, ww))
sides = np.array(sides); area_rel_img = sides[:, 0]*sides[:, 1]/(h*w_); area_rel_quad = sides[:, 0]*sides[:, 1]/(224*224)
print("crop efetivo: lado h médio", sides[:, 0].mean().round(1), "min", sides[:, 0].min(), "max", sides[:, 0].max(),
      "| fração = center-crop 224x224 (fallback):", ((sides[:, 0] == 224) & (sides[:, 1] == 224)).mean().round(3))
print("área do crop / área da imagem 224x299: média", area_rel_img.mean().round(3), "min", area_rel_img.min().round(3), "max", area_rel_img.max().round(3))
print("área do crop / área do quadrado 224x224: média", area_rel_quad.mean().round(3), "min", area_rel_quad.min().round(3))
# Se a escala fosse aplicada ao quadrado 224x224 (caso 'pretendido'): lado = 224*sqrt(0,7..1)
print("referência: se scale valesse sobre 224x224, lado médio seria", (224*np.sqrt(np.random.uniform(.7, 1, 20000))).mean().round(1))
