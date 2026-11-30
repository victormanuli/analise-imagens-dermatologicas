"""Sessão 2: SVM e Random Forest nos 3 níveis, busca de hiperparâmetros pela BACC na validação fixa
(seção 8.3). Usa só treino e validação; o teste não é lido.
uso: python -m src.sessao2_modelos"""
import itertools, time, datetime
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, dados

SEMENTE = 42
EXCLUIR = {"image_id", "dice_otsu", "jaccard_otsu"}   # Dice/Jaccard usam a máscara de referência: nunca entram como feature
NIVEIS = {
    1: (dados.NIVEL_1, ["resto", "melanoma"]),
    2: (dados.NIVEL_2, ["benigno", "maligno"]),
    3: (dados.NIVEL_3, dados.CLASSES_7),
}
ESPACO = {
    "svm": [dict(C=C, gamma=g) for C, g in itertools.product([0.1, 1, 10, 100], ["scale", 0.001, 0.01])],
    "rf": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l)
           for n, d, l in itertools.product([200, 500], [None, 10, 20], [1, 5])],
}
PKL = config.DATA / "processed" / "pkl"
MODELOS = config.RAIZ / "models"
PRED = config.RESULTADOS / "predicoes"
TAB = config.RESULTADOS / "tabelas"


def montar(cfg, modelo, n_jobs=1, proba=False):
    if modelo == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", probability=proba, random_state=SEMENTE, **cfg)
    else:
        clf = RandomForestClassifier(class_weight="balanced", random_state=SEMENTE, n_jobs=n_jobs, **cfg)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])


def ajustar_avaliar(cfg, modelo, Xtr, ytr, Xva, yva, n_jobs=1):
    """Critério de escolha (seção 8.3, regra única da 10.1): BACC de validação com a classe de MAIOR PROBABILIDADE.
    O SVM é ajustado com probability=True (Platt); a BACC do predict() fica só como coluna de referência."""
    t = time.time()
    p = montar(cfg, modelo, n_jobs, proba=True).fit(Xtr, ytr)
    return balanced_accuracy_score(yva, p.predict_proba(Xva).argmax(1)), time.time() - t, balanced_accuracy_score(yva, p.predict(Xva))


def main():
    spl = config.DATA / "splits"
    tr, va = pd.read_csv(spl / "train.csv"), pd.read_csv(spl / "val.csv")      # teste NÃO é lido
    hash_split = dados.sha256(spl / "train.csv")[:12] + dados.sha256(spl / "val.csv")[:12]
    feats = pd.read_csv(config.DATA / "features" / "features.csv")
    cols = [c for c in feats.columns if c not in EXCLUIR]
    tr, va = tr.merge(feats, on="image_id", how="left"), va.merge(feats, on="image_id", how="left")
    assert tr[cols].shape[0] == len(tr) and va[cols].shape[0] == len(va)
    assert not tr.seg_falhou.isna().any() and not va.seg_falhou.isna().any(), "imagem sem features"
    print(len(cols), "features;", "NaN no CSV bruto (treino+val):", int(tr[cols].isna().sum().sum() + va[cols].isna().sum().sum()))
    for d in (PKL, MODELOS, PRED, TAB):
        d.mkdir(parents=True, exist_ok=True)
    Xtr, Xva = tr[cols].values, va[cols].values
    busca, resumo = [], []
    for nivel, (mapa, nomes) in NIVEIS.items():
        ytr, yva = tr.dx.map(mapa).values, va.dx.map(mapa).values
        for nome, strat in (("dummy_majoritario", "most_frequent"), ("dummy_estratificado", "stratified")):
            d = DummyClassifier(strategy=strat, random_state=SEMENTE).fit(Xtr, ytr)
            resumo.append(dict(modelo=nome, nivel=nivel, bacc_val=balanced_accuracy_score(yva, d.predict(Xva)),
                               bacc_ajustada_val=balanced_accuracy_score(yva, d.predict(Xva), adjusted=True)))
        for modelo in ("svm", "rf"):
            arq = PKL / f"busca_{modelo}_nivel{nivel}_seed{SEMENTE}.pkl"
            meta = {"seed": SEMENTE, "espaco": ESPACO[modelo], "hash_split": hash_split, "cols": cols,
                    "criterio": "argmax_proba_v2"}   # v1 (descartado) escolhia o SVM pelo predict()
            res = None
            if arq.exists():
                dd = joblib.load(arq)
                if dd["meta"] == meta:
                    res = dd["dados"]
            if res is None:
                t0 = time.time()
                if modelo == "svm":   # fits independentes, um por CPU
                    res = Parallel(n_jobs=config.MAX_CPUS)(
                        delayed(ajustar_avaliar)(c, modelo, Xtr, ytr, Xva, yva) for c in ESPACO[modelo])
                else:                 # RF já usa n_jobs internamente
                    res = [ajustar_avaliar(c, modelo, Xtr, ytr, Xva, yva, config.MAX_CPUS) for c in ESPACO[modelo]]
                joblib.dump({"dados": res, "meta": meta}, arq)
                print(f"nível {nivel} {modelo}: busca {time.time() - t0:.0f}s", flush=True)
            for c, (b, t, bp) in zip(ESPACO[modelo], res):
                busca.append(dict(modelo=modelo, nivel=nivel, **c, bacc_val=b, bacc_val_predict=bp, segundos=t))
            i = int(np.argmax([r[0] for r in res]))
            cfg = ESPACO[modelo][i]
            # reajusta a melhor configuração (só treino); SVM precisa de probability=True para as probabilidades
            pipe = montar(cfg, modelo, config.MAX_CPUS, proba=True).fit(Xtr, ytr)
            prob, pred_predict = pipe.predict_proba(Xva), pipe.predict(Xva)
            # Regra única (seções 10.1 e 10.4, correção pós-A2): y_pred = argmax de prob_*. No SVM, predict() usa a
            # função de decisão e discorda das probabilidades de Platt em 19-29% das imagens; guardamos como y_pred_predict.
            assert list(pipe.classes_) == list(range(len(nomes)))
            pred = prob.argmax(1)
            out = va[["image_id", "lesion_id"]].copy()
            out["y_true"], out["y_pred"], out["y_pred_predict"] = yva, pred, pred_predict
            for k, n in enumerate(nomes):
                out[f"prob_{n}"] = prob[:, k]
            out.to_csv(PRED / f"{modelo}_nivel{nivel}_seed{SEMENTE}_val.csv", index=False)
            joblib.dump({"dados": pipe, "meta": {"seed": SEMENTE, "cfg": cfg, "nivel": nivel, "hash_split": hash_split,
                                                 "cols": cols, "data": str(datetime.date.today())}},
                        MODELOS / f"{modelo}_nivel{nivel}_seed{SEMENTE}.pkl")
            resumo.append(dict(modelo=modelo, nivel=nivel, cfg=str(cfg), n_configs=len(ESPACO[modelo]),
                               bacc_val=balanced_accuracy_score(yva, pred),
                               bacc_val_predict=balanced_accuracy_score(yva, pred_predict),
                               bacc_ajustada_val=balanced_accuracy_score(yva, pred, adjusted=True),
                               segundos_busca=sum(r[1] for r in res)))
            assert len(out) == len(va) and out.shape[1] == 5 + len(nomes)
            print(resumo[-1], flush=True)
    pd.DataFrame(busca).to_csv(TAB / "classico_busca_hiperparametros.csv", index=False)
    pd.DataFrame(resumo).to_csv(TAB / "classico_resumo_validacao.csv", index=False)


if __name__ == "__main__":
    main()
