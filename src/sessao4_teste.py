"""Sessão 4: inferência no TESTE (única leitura de test.csv no projeto, depois do congelamento da seção 10.8).

Etapas: (1) confere o SHA-256 de cada modelo contra results/tabelas/congelamento_sha256.csv;
(2) extrai as features clássicas do teste (mesmos parâmetros de src/classico.py) e prediz com SVM e RF;
(3) prediz com as 9 CNN na GPU de referência (Tesla T4) e confere que a validação reproduz as predições salvas.
Nada é reajustado. Uso: python -m src.sessao4_teste  (job: src/slurm/teste.sbatch)"""
import datetime
import json
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import classico, config, dados, sessao2_features as s2f

MODELOS = config.RAIZ / "models"
PRED = config.RESULTADOS / "predicoes"
TAB = config.RESULTADOS / "tabelas"
PKL = config.DATA / "processed" / "pkl"
NOMES = {1: ["resto", "melanoma"], 2: ["benigno", "maligno"], 3: dados.CLASSES_7}
MAPAS = {1: dados.NIVEL_1, 2: dados.NIVEL_2, 3: dados.NIVEL_3}


def conferir_hashes():
    cong = pd.read_csv(TAB / "congelamento_sha256.csv")
    for _, r in cong.iterrows():
        if r.arquivo.startswith("models/"):
            assert dados.sha256(config.RAIZ / r.arquivo) == r.sha256, f"hash diferente do congelado: {r.arquivo}"
    print("hashes dos modelos conferem com o congelamento:", int(cong.arquivo.str.startswith("models/").sum()), flush=True)


def salvar(df_base, y, prob, nomes, arq, extra=None):
    out = df_base[["image_id", "lesion_id"]].copy()
    out["y_true"], out["y_pred"] = y, prob.argmax(1)
    if extra is not None:
        out["y_pred_predict"] = extra
    for j, n in enumerate(nomes):
        out[f"prob_{n}"] = prob[:, j]
    assert len(out) == len(df_base) and np.allclose(prob.sum(1), 1, atol=1e-4) and not out.isna().any().any()
    out.to_csv(PRED / arq, index=False)


def classico_teste(te):
    arq = config.DATA / "features" / "features_teste.csv"
    ids = te.image_id.tolist()
    res = Parallel(n_jobs=config.MAX_CPUS)(delayed(s2f.processar)(i, classico.CANAL_SEG, True) for i in ids)
    f = pd.DataFrame(res).set_index("image_id").loc[ids].reset_index()
    f.to_csv(arq, index=False)
    print("features do teste:", f.shape, "NaN no CSV bruto:", int(f.isna().sum().sum()), "seg_falhou:", int(f.seg_falhou.sum()), flush=True)
    d = te.merge(f, on="image_id", how="left")
    assert not d.seg_falhou.isna().any() and len(d) == len(te)
    for modelo in ("svm", "rf"):
        for nivel in (1, 2, 3):
            m = joblib.load(MODELOS / f"{modelo}_nivel{nivel}_seed42.pkl")      # .pkl gerado por nós, hash conferido
            pipe, cols = m["dados"], m["meta"]["cols"]
            assert not set(cols) - set(d.columns)
            X = d[cols].values
            prob = pipe.predict_proba(X)
            assert list(pipe.classes_) == list(range(len(NOMES[nivel])))
            y = te.dx.map(MAPAS[nivel]).values
            salvar(te, y, prob, NOMES[nivel], f"{modelo}_nivel{nivel}_seed42_test.csv",
                   extra=pipe.predict(X) if modelo == "svm" else None)
            print("ok", modelo, nivel, flush=True)
    return f


def cnn_teste(te):
    import timm
    import torch
    from torch.utils.data import DataLoader
    from . import cnn
    gpu = torch.cuda.get_device_name(0)
    print("torch", torch.__version__, "cuda", torch.version.cuda, gpu, flush=True)
    assert config.GPU_ESPERADA in gpu, f"GPU {gpu!r}: a inferência deve rodar na {config.GPU_ESPERADA} (seção 9.2)"
    va = pd.read_csv(config.DATA / "splits" / "val.csv")
    arr_te = cnn.cache_imagens("test", te)
    arr_va = cnn.cache_imagens("val", va)
    print("cache:", arr_te.shape, arr_va.shape, flush=True)
    dev = torch.device("cuda")
    verif = []
    for nivel in (1, 2, 3):
        k = len(NOMES[nivel])
        yte, yva = te.dx.map(MAPAS[nivel]).values, va.dx.map(MAPAS[nivel]).values
        for seed in config.SEMENTES_CNN:
            ck = torch.load(MODELOS / f"cnn_nivel{nivel}_seed{seed}_melhor.pt", map_location=dev, weights_only=False)
            m = timm.create_model(cnn.ARQUITETURA, pretrained=False, num_classes=k).to(dev)
            m.load_state_dict(ck["modelo"])
            dl = lambda a, y: DataLoader(cnn.DS(a, y, False), batch_size=64, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
            pva = cnn.prever(m, dl(arr_va, yva), dev)
            salvo = pd.read_csv(PRED / f"cnn_nivel{nivel}_seed{seed}_val.csv")
            dif = float(np.abs(pva - salvo[[f"prob_{n}" for n in NOMES[nivel]]].values).max())
            igual = bool((pva.argmax(1) == salvo.y_pred.values).all())
            verif.append(dict(nivel=nivel, seed=seed, dif_max_prob_val=dif, y_pred_val_identico=igual))
            print("val reproduzida:", verif[-1], flush=True)
            pte = cnn.prever(m, dl(arr_te, yte), dev)
            salvar(te, yte, pte, NOMES[nivel], f"cnn_nivel{nivel}_seed{seed}_test.csv")
    return gpu, torch.__version__, verif


def main():
    conferir_hashes()
    te = pd.read_csv(config.DATA / "splits" / "test.csv")                 # ÚNICA leitura do teste (seção 16)
    assert len(te) == 1503
    PRED.mkdir(parents=True, exist_ok=True)
    classico_teste(te)
    gpu, tv, verif = cnn_teste(te)
    info = dict(gpu=gpu, torch=tv, data=str(datetime.datetime.now()), n_teste=len(te), verificacao_validacao=verif,
                hash_test_csv=dados.sha256(config.DATA / "splits" / "test.csv"))
    json.dump(info, open(TAB / "inferencia_teste_info.json", "w"), indent=1)
    print("FIM", info, flush=True)


if __name__ == "__main__":
    main()
