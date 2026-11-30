"""Correção pós-A2 (item 1): regrava as predições de validação dos modelos clássicos com y_pred = argmax(prob_*),
sem refazer a busca nem o ajuste (usa os modelos salvos em models/). Só validação; o teste não é lido.
Guarda o predict() antigo em y_pred_predict e atualiza classico_resumo_validacao.csv.
uso: python -m src.sessao2_corrige_pred"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import avaliacao, config, sessao2_modelos as s2

spl = config.DATA / "splits"
va = pd.read_csv(spl / "val.csv")                                     # teste NÃO é lido
feats = pd.read_csv(config.DATA / "features" / "features.csv")
va = va.merge(feats, on="image_id", how="left")
resumo = pd.read_csv(s2.TAB / "classico_resumo_validacao.csv")
for col in ("bacc_val_predict", "bacc_val_lesao", "bacc_ajustada_val_lesao", "concordancia_predict_argmax"):
    resumo[col] = np.nan
log = []
for nivel, (mapa, nomes) in s2.NIVEIS.items():
    for modelo in ("svm", "rf"):
        arq = s2.PRED / f"{modelo}_nivel{nivel}_seed{s2.SEMENTE}_val.csv"
        old = pd.read_csv(arq)
        m = joblib.load(s2.MODELOS / f"{modelo}_nivel{nivel}_seed{s2.SEMENTE}.pkl")
        pipe, cols = m["dados"], m["meta"]["cols"]
        X, y = va[cols].values, va.dx.map(mapa).values
        prob, pred_predict = pipe.predict_proba(X), pipe.predict(X)
        assert list(pipe.classes_) == list(range(len(nomes)))
        assert (old.image_id.values == va.image_id.values).all() and (old.y_true.values == y).all()
        dmax = np.abs(old[[f"prob_{n}" for n in nomes]].values - prob).max()
        assert dmax < 1e-9, f"probabilidades regeneradas diferem das salvas ({dmax})"
        assert (old.y_pred.values == pred_predict).all(), "y_pred antigo não era o predict() do modelo"
        out = old.copy()
        out["y_pred"], out["y_pred_predict"] = prob.argmax(1), pred_predict
        out = out[["image_id", "lesion_id", "y_true", "y_pred", "y_pred_predict"] + [f"prob_{n}" for n in nomes]]
        assert len(out) == len(va) and np.allclose(out[[f"prob_{n}" for n in nomes]].sum(1), 1)
        out.to_csv(arq, index=False)
        r = (resumo.modelo == modelo) & (resumo.nivel == nivel)
        resumo.loc[r, "bacc_val"] = avaliacao.bacc_imagem(out)
        resumo.loc[r, "bacc_ajustada_val"] = avaliacao.bacc_imagem(out, ajustada=True)
        resumo.loc[r, "bacc_val_predict"] = balanced_accuracy_score(out.y_true, out.y_pred_predict)
        resumo.loc[r, "bacc_val_lesao"] = avaliacao.bacc_lesao(out)
        resumo.loc[r, "bacc_ajustada_val_lesao"] = avaliacao.bacc_lesao(out, ajustada=True)
        resumo.loc[r, "concordancia_predict_argmax"] = (out.y_pred == out.y_pred_predict).mean()
        print(modelo, nivel, "prob idênticas (dif máx %.1e)" % dmax, "| concordância", (out.y_pred == out.y_pred_predict).mean().round(4),
              "| BACC argmax", round(avaliacao.bacc_imagem(out), 4), "| predict", round(balanced_accuracy_score(out.y_true, out.y_pred_predict), 4),
              "| lesão", round(avaliacao.bacc_lesao(out), 4), flush=True)
resumo.to_csv(s2.TAB / "classico_resumo_validacao.csv", index=False)
print(resumo.round(4).to_string())
