"""Sessão 3: treina uma CNN para um (nível, semente). Só treino e validação.

Uso: python -m src.sessao3_cnn --nivel 1 --seed 42 [--amostra 96 --epocas 4 --tag _teste]
     python -m src.sessao3_cnn --cache      # só monta o cache de imagens (job de CPU)
"""
import argparse
import datetime
import json

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from . import cnn, config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--amostra", type=int, default=None)
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    tr, va = cnn.carregar_split("train", a.amostra), cnn.carregar_split("val", a.amostra)
    arr_tr, arr_va = cnn.cache_imagens("train", tr, a.amostra), cnn.cache_imagens("val", va, a.amostra)
    print("cache:", arr_tr.shape, arr_va.shape, flush=True)
    if a.cache:
        return
    import torch
    gpu = torch.cuda.get_device_name(0)
    print("torch", torch.__version__, "cuda", torch.version.cuda, gpu, flush=True)
    assert config.GPU_ESPERADA in gpu, f"GPU {gpu!r}: treino e inferência devem rodar na {config.GPU_ESPERADA} (seção 9.2)"
    res = cnn.treinar(a.nivel, a.seed, tr, va, arr_tr, arr_va, tag=a.tag, epocas_max=a.epocas)
    out = cnn.salvar_predicoes(res, va, a.nivel, a.seed, a.tag)
    bacc = balanced_accuracy_score(out.y_true, out.y_pred)
    bacc_aj = balanced_accuracy_score(out.y_true, out.y_pred, adjusted=True)
    probs = out[[c for c in out.columns if c.startswith("prob_")]].values
    auc = roc_auc_score(out.y_true, probs[:, 1]) if a.nivel < 3 else roc_auc_score(out.y_true, probs, multi_class="ovr", average="macro")
    h = pd.DataFrame(res["est"]["hist"])
    h.to_csv(config.RESULTADOS / "tabelas" / f"cnn_historico_nivel{a.nivel}_seed{a.seed}{a.tag}.csv", index=False)
    resumo = dict(nivel=a.nivel, seed=a.seed, bacc_val=bacc, bacc_ajustada_val=bacc_aj, auc_val=auc,
                  melhor_epoca=res["melhor_ep"], ultima_epoca=res["parou_ep"], parou_antecipado=res["parou_antecipado"],
                  segundos_treino=float(h.segundos.sum()), pesos=cnn.PESOS, gpu=gpu, aug=cnn.AUG_VERSAO, drop_last=cnn.DROP_LAST, data=str(datetime.date.today()))
    json.dump(resumo, open(config.RESULTADOS / "tabelas" / f"cnn_resumo_nivel{a.nivel}_seed{a.seed}{a.tag}.json", "w"), indent=1)
    print("RESUMO", resumo, flush=True)


if __name__ == "__main__":
    main()
