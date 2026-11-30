"""Reavalia os 9 checkpoints v1 (augmentation antiga, treinados na RTX 4090) na GPU de referência atual (Tesla T4),
só na validação, para separar o efeito da augmentation do efeito da GPU. O teste não é lido.
uso: python -m src.sessao3_reavalia_v1"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import cnn, config

va = cnn.carregar_split("val")
arr = cnn.cache_imagens("val", va)
gpu = torch.cuda.get_device_name(0)
assert config.GPU_ESPERADA in gpu, gpu
dev = torch.device("cuda")
saida = config.RESULTADOS / "anterior_rrc_v1" / "predicoes_t4"
saida.mkdir(exist_ok=True)
for n in (1, 2, 3):
    mapa, nomes = cnn.NIVEIS[n]
    yva = va.dx.map(mapa).values
    for s in config.SEMENTES_CNN:
        ck = torch.load(cnn.MODELOS / "anterior_rrc_v1" / f"cnn_nivel{n}_seed{s}_melhor.pt", map_location=dev, weights_only=False)
        m = cnn.criar_modelo(len(nomes)).to(dev)
        m.load_state_dict(ck["modelo"])
        dl = DataLoader(cnn.DS(arr, yva, False), batch_size=64, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
        prob = cnn.prever(m, dl, dev)
        out = va[["image_id", "lesion_id"]].copy()
        out["y_true"], out["y_pred"] = yva, prob.argmax(1)
        for j, nm in enumerate(nomes):
            out[f"prob_{nm}"] = prob[:, j]
        out.to_csv(saida / f"cnn_nivel{n}_seed{s}_val.csv", index=False)
        ant = pd.read_csv(config.RESULTADOS / "anterior_rrc_v1" / "predicoes" / f"cnn_nivel{n}_seed{s}_val.csv")
        print(n, s, gpu, "dif máx prob vs 4090 (v1 original): %.1e" % np.abs(ant[out.columns[4:]].values - prob).max(), flush=True)
