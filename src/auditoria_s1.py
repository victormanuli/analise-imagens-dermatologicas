"""Verificação da Sessão 1 sobre as imagens tratadas: ids, dimensões, imagens vazias, log de pelos."""
import cv2, numpy as np, pandas as pd
from . import config, dados
pasta = config.DATA / "processed" / "images"
arqs = sorted(pasta.glob("*.png"))
ids = [a.stem for a in arqs]
meta = dados.carregar_metadados(ids_imagens=ids)     # asserts da seção 4.4 com as imagens TRATADAS
print("asserts 4.4 OK:", len(ids), "imagens tratadas")
rng = np.random.default_rng(42)
amostra = rng.choice(len(arqs), 300, replace=False)
medias = []
for k in amostra:
    im = cv2.imread(str(arqs[k])); assert im.shape == (450, 600, 3); medias.append(im.mean())
print("300 imagens ao acaso: todas 450x600x3; brilho médio min/med/max = %.0f/%.0f/%.0f" % (min(medias), np.median(medias), max(medias)))
log = pd.read_csv(config.DATA / "processed" / "images_log_pelos.csv")
assert len(log) == 10015
print("fração de pelos: mediana %.3f p95 %.3f max %.3f" % (log.frac_pelo.median(), log.frac_pelo.quantile(.95), log.frac_pelo.max()))
