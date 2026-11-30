"""Sessão 2: segmentação (Otsu) + features para as imagens de TREINO e VALIDAÇÃO (nunca teste).
uso: python -m src.sessao2_features <njobs> [limite] [canal] [saida_csv]
Cache em chunks .pkl (seção 14.1); retoma de onde parou."""
import sys, time, datetime
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config, classico, dados

IMG = config.DATA / "processed" / "images"
REF = config.DATA / "processed" / "masks_ref"
MASKS = config.DATA / "processed" / "masks"
PKL = config.DATA / "processed" / "pkl"
CHUNK = 250


def processar(image_id, canal, salvar_mascara):
    bgr = cv2.imread(str(IMG / f"{image_id}.png"))
    f, mask = classico.extrair_features(bgr, canal)
    ref = cv2.imread(str(REF / f"{image_id}_segmentation.png"), 0) > 127
    f["dice_otsu"], f["jaccard_otsu"] = classico.dice_jaccard(mask, ref)   # só para medir a qualidade
    if salvar_mascara:
        cv2.imwrite(str(MASKS / f"{image_id}.png"), mask.astype(np.uint8) * 255)
    f["image_id"] = image_id
    return f


def main():
    njobs = min(int(sys.argv[1]), config.MAX_CPUS)
    limite = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "0" else None
    canal = sys.argv[3] if len(sys.argv) > 3 else classico.CANAL_SEG
    saida = Path(sys.argv[4]) if len(sys.argv) > 4 else config.DATA / "features" / "features.csv"
    spl = config.DATA / "splits"
    tr, va = pd.read_csv(spl / "train.csv"), pd.read_csv(spl / "val.csv")   # teste NÃO é lido aqui
    ids = pd.concat([tr, va]).image_id.tolist()
    if limite:
        ids = list(np.random.RandomState(0).permutation(ids)[:limite])
    PKL.mkdir(parents=True, exist_ok=True); MASKS.mkdir(parents=True, exist_ok=True)
    hash_split = dados.sha256(spl / "train.csv")[:12] + dados.sha256(spl / "val.csv")[:12]
    tag = f"{canal}_{limite or 'all'}"
    linhas = []
    t0 = time.time()
    for i in range(0, len(ids), CHUNK):
        lote = ids[i:i + CHUNK]
        arq = PKL / f"features_{tag}_chunk{i // CHUNK:03d}.pkl"
        meta = {"canal": canal, "hash_split": hash_split, "ids": lote}
        if arq.exists():
            d = joblib.load(arq)
            if d["meta"] == meta:
                linhas += d["dados"]; continue
        res = Parallel(n_jobs=njobs)(delayed(processar)(x, canal, limite is None) for x in lote)
        joblib.dump({"dados": res, "meta": meta}, arq)
        linhas += res
        print(f"{i + len(lote)}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(linhas).set_index("image_id").loc[ids].reset_index()
    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida, index=False)
    print("salvo", saida, df.shape, "NaN:", int(df.isna().sum().sum()))


if __name__ == "__main__":
    main()
