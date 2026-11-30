"""Acrescenta ao resumo do clássico as métricas por lesão e a concordância predict x argmax, lendo só os arquivos de
predição de validação (seção 10.1). Roda depois de sessao2_modelos. O teste não é lido.
uso: python -m src.sessao2_resumo_lesao"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import avaliacao, config

T = config.RESULTADOS / "tabelas" / "classico_resumo_validacao.csv"
res = pd.read_csv(T)
for c in ("bacc_val_predict", "bacc_val_lesao", "bacc_ajustada_val_lesao", "concordancia_predict_argmax"):
    res[c] = np.nan
for i, r in res.iterrows():
    if r.modelo not in ("svm", "rf"):
        continue
    d = pd.read_csv(config.RESULTADOS / "predicoes" / f"{r.modelo}_nivel{int(r.nivel)}_seed42_val.csv")
    assert (d.y_pred == avaliacao.y_argmax(d)).all() and len(d) == 1503
    assert abs(avaliacao.bacc_imagem(d) - r.bacc_val) < 1e-9
    res.loc[i, "bacc_val_predict"] = balanced_accuracy_score(d.y_true, d.y_pred_predict)
    res.loc[i, "bacc_val_lesao"] = avaliacao.bacc_lesao(d)
    res.loc[i, "bacc_ajustada_val_lesao"] = avaliacao.bacc_lesao(d, True)
    res.loc[i, "concordancia_predict_argmax"] = (d.y_pred == d.y_pred_predict).mean()
res.to_csv(T, index=False)
print(res.drop(columns=["cfg"]).round(4).to_string())
