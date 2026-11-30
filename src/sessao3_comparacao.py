"""Tabelas de validação: (a) clássico x CNN com a regra única argmax(prob_*), por imagem e por lesão;
(b) CNN v1 (augmentation antiga, arquivada em results/anterior_rrc_v1) x v2. Só validação.
uso: python -m src.sessao3_comparacao"""
import numpy as np
import pandas as pd

from . import avaliacao, config

PRED, ANT = config.RESULTADOS / "predicoes", config.RESULTADOS / "anterior_rrc_v1" / "predicoes"
NOMES = {1: "melanoma vs resto", 2: "maligno vs benigno", 3: "7 classes"}


def auc(df, nivel):
    from sklearn.metrics import roc_auc_score
    p = df[avaliacao.colunas_prob(df)].values
    return roc_auc_score(df.y_true, p[:, 1]) if nivel < 3 else roc_auc_score(df.y_true, p, multi_class="ovr", average="macro")


def metricas(arq, nivel):
    d = pd.read_csv(arq)
    return dict(bacc_img=avaliacao.bacc_imagem(d), bacc_aj=avaliacao.bacc_imagem(d, True), bacc_lesao=avaliacao.bacc_lesao(d), auc=auc(d, nivel))


# (a) clássico x CNN
lin = []
for n in (1, 2, 3):
    for m in ("svm", "rf"):
        lin.append(dict(nivel=n, formulacao=NOMES[n], modelo=m.upper(), n_exec=1, **{k: v for k, v in metricas(PRED / f"{m}_nivel{n}_seed42_val.csv", n).items()},
                        **{k + "_dp": np.nan for k in ("bacc_img", "bacc_aj", "bacc_lesao", "auc")}))
    ms = pd.DataFrame([metricas(PRED / f"cnn_nivel{n}_seed{s}_val.csv", n) for s in config.SEMENTES_CNN])
    lin.append(dict(nivel=n, formulacao=NOMES[n], modelo="CNN (EfficientNet-B0, 3 sementes)", n_exec=3,
                    **ms.mean().to_dict(), **{k + "_dp": v for k, v in ms.std(ddof=1).items()}))
a = pd.DataFrame(lin)
a.to_csv(config.RESULTADOS / "tabelas" / "classico_vs_cnn_validacao.csv", index=False)
print("== clássico x CNN (validação; BACC imagem / ajustada / lesão / AUC) ==")
print(a.round(3).to_string())

# (b) CNN antes x depois
lin = []
for n in (1, 2, 3):
    for s in config.SEMENTES_CNN:
        v1, v2 = metricas(ANT / f"cnn_nivel{n}_seed{s}_val.csv", n), metricas(PRED / f"cnn_nivel{n}_seed{s}_val.csv", n)
        h1 = pd.read_csv(config.RESULTADOS / "anterior_rrc_v1" / "tabelas" / f"cnn_historico_nivel{n}_seed{s}.csv")
        h2 = pd.read_csv(config.RESULTADOS / "tabelas" / f"cnn_historico_nivel{n}_seed{s}.csv")
        v1t = metricas(config.RESULTADOS / "anterior_rrc_v1" / "predicoes_t4" / f"cnn_nivel{n}_seed{s}_val.csv", n)
        lin.append(dict(nivel=n, seed=s, bacc_v1_4090=v1["bacc_img"], bacc_v1_t4=v1t["bacc_img"], dif_gpu=v1t["bacc_img"] - v1["bacc_img"],
                        dif_aug=v2["bacc_img"] - v1t["bacc_img"], bacc_v1=v1["bacc_img"], bacc_v2=v2["bacc_img"], dif_bacc=v2["bacc_img"] - v1["bacc_img"],
                        bacc_lesao_v1=v1["bacc_lesao"], bacc_lesao_v2=v2["bacc_lesao"], auc_v1=v1["auc"], auc_v2=v2["auc"],
                        epocas_v1=len(h1), epocas_v2=len(h2),
                        melhor_ep_v1=int(h1[h1.etapa == 2].bacc_val.idxmax() + 1), melhor_ep_v2=int(h2[h2.etapa == 2].bacc_val.idxmax() + 1)))
b = pd.DataFrame(lin)
b.to_csv(config.RESULTADOS / "tabelas" / "cnn_comparacao_v1_v2_validacao.csv", index=False)
print("== CNN v1 x v2 por semente ==")
print(b.round(4).to_string())
r = b.groupby("nivel")[["bacc_v1_4090", "bacc_v1_t4", "dif_gpu", "dif_aug", "bacc_v1", "bacc_v2", "bacc_lesao_v1", "bacc_lesao_v2", "auc_v1", "auc_v2"]].agg(["mean", "std"])
print(r.round(4).to_string())
r.to_csv(config.RESULTADOS / "tabelas" / "cnn_comparacao_v1_v2_resumo.csv")
