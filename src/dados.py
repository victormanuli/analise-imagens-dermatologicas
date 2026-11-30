"""Leitura dos metadados, mapeamento dos níveis, divisão por lesão e tabelas de atalhos."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config

NIVEL_1 = {"mel": 1, "nv": 0, "bkl": 0, "bcc": 0, "akiec": 0, "vasc": 0, "df": 0}  # melanoma vs resto
NIVEL_2 = {"mel": 1, "bcc": 1, "akiec": 1, "nv": 0, "bkl": 0, "vasc": 0, "df": 0}  # maligno vs benigno
CLASSES_7 = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NIVEL_3 = {c: i for i, c in enumerate(CLASSES_7)}

CONTAGEM_REFERENCIA = {"nv": 6705, "mel": 1113, "bkl": 1099, "bcc": 514, "akiec": 327, "vasc": 142, "df": 115}
COLUNAS_SPLIT = ["image_id", "lesion_id", "dx", "dx_type", "dataset", "age", "sex", "localization", "fold"]


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def carregar_metadados(caminho=None, ids_imagens=None):
    """Lê o CSV original e roda os asserts da seção 4.4."""
    caminho = caminho or config.DATA / "raw" / "HAM10000_metadata.csv"
    meta = pd.read_csv(caminho)
    assert meta.image_id.is_unique
    assert meta.groupby("lesion_id").dx.nunique().max() == 1, "lesão com mais de um diagnóstico"
    assert meta.dx.value_counts().to_dict() == CONTAGEM_REFERENCIA, "contagem por classe difere da tabela 4.2"
    assert meta.lesion_id.nunique() == 7470
    if ids_imagens is not None:
        ids = set(ids_imagens)
        assert ids <= set(meta.image_id), "imagem sem linha no CSV"
        assert len(ids) == 10015 == len(meta)
    return meta


def dividir(meta):
    """Seção 6.1: StratifiedGroupKFold por lesão, 20 folds; devolve cópia com coluna `fold`."""
    sgkf = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEMENTE_DIVISAO)
    fold = np.empty(len(meta), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(meta, meta.dx, groups=meta.lesion_id)):
        fold[idx] = k
    meta = meta.copy()
    meta["fold"] = fold
    meta["conjunto"] = np.where(meta.fold.isin(config.FOLDS_TESTE), "test",
                         np.where(meta.fold.isin(config.FOLDS_VAL), "val", "train"))
    return meta


def checar_divisao(meta):
    """Seção 6.2. Devolve tabela de contagem por classe e conjunto."""
    lesoes = meta.groupby("lesion_id").conjunto.nunique()
    assert lesoes.max() == 1, "lesion_id em mais de um conjunto"
    ct = pd.crosstab(meta.dx, meta.conjunto)[["train", "val", "test"]]
    assert (ct[["val", "test"]] > 0).all().all(), "classe ausente em val ou teste"
    assert ct.values.sum() == len(meta)
    return ct


def salvar_splits(meta, pasta=None):
    pasta = pasta or config.DATA / "splits"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome in ("train", "val", "test"):
        meta[meta.conjunto == nome][COLUNAS_SPLIT].to_csv(pasta / f"{nome}.csv", index=False)


def tabelas_atalhos(meta, pasta=None):
    """Seção 4.3: dataset x dx e dx_type x dx (contagem e proporção por linha)."""
    pasta = pasta or config.RESULTADOS / "tabelas"
    pasta.mkdir(parents=True, exist_ok=True)
    saida = {}
    for col in ("dataset", "dx_type"):
        cont = pd.crosstab(meta[col], meta.dx)[CLASSES_7]
        cont["total"] = cont.sum(axis=1)
        prop = cont[CLASSES_7].div(cont.total, axis=0).round(4)
        cont.to_csv(pasta / f"atalho_{col}_x_dx_contagem.csv")
        prop.to_csv(pasta / f"atalho_{col}_x_dx_proporcao_por_linha.csv")
        saida[col] = (cont, prop)
    return saida
