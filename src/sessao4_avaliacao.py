"""Sessão 4: avaliação a partir de results/predicoes/*_<conjunto>.csv (nenhum modelo é reexecutado aqui).
Uso: python -m src.sessao4_avaliacao [--conjunto test|val] [--saida DIR]
`--conjunto val` serve para depurar o código sem tocar no teste; a saída oficial é a do teste, em results/."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_curve

from . import avaliacao as av, config, dados

COR = {"svm": "#E69F00", "rf": "#009E73", "cnn": "#0072B2", "cnn_colapso": "#CC79A7"}
ROT = {"svm": "SVM", "rf": "Random Forest", "cnn": "EfficientNet-B0"}
MAPAS = {1: dados.NIVEL_1, 2: dados.NIVEL_2, 3: dados.NIVEL_3}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


# ---------------------------------------------------------------- preparação
def carregar(conj, base):
    """Predições de todos os modelos; confere a ordem das imagens contra o CSV do conjunto."""
    P = {}
    for nivel in (1, 2, 3):
        for modelo, ss in (("svm", [42]), ("rf", [42]), ("cnn", list(config.SEMENTES_CNN))):
            for s in ss:
                df = av.ler_pred(modelo, nivel, s, conj)
                assert (df.image_id.values == base.image_id.values).all() and (df.lesion_id.values == base.lesion_id.values).all()
                assert (df.y_true.values == base.dx.map(MAPAS[nivel]).values).all()
                assert (df.y_pred.values == av.y_argmax(df)).all()
                P[(modelo, nivel, s)] = df
    return P


def dummies(base):
    """DummyClassifier ajustado nos rótulos do treino (seção 10.6); piso de comparação."""
    tr = pd.read_csv(config.DATA / "splits" / "train.csv")
    out = {}
    for nome, strat in (("dummy_majoritario", "most_frequent"), ("dummy_estratificado", "stratified")):
        for nivel in (1, 2, 3):
            d = DummyClassifier(strategy=strat, random_state=42).fit(np.zeros((len(tr), 1)), tr.dx.map(MAPAS[nivel]))
            pr = d.predict_proba(np.zeros((len(base), 1)))
            k = len(av.NOMES[nivel])
            full = np.zeros((len(base), k)); full[:, d.classes_] = pr
            df = base[["image_id", "lesion_id"]].copy(); df["y_true"] = base.dx.map(MAPAS[nivel]).values
            for j, n in enumerate(av.NOMES[nivel]):
                df[f"prob_{n}"] = full[:, j]
            df["y_pred"] = av.y_argmax(df)
            out[(nome, nivel, 42)] = df
    return out


def unidades(df, R):
    """(y, P) por imagem e por lesão; `idx` = reamostras correspondentes."""
    yl, Pl = av.agregar_lesao(df)
    return {"imagem": (df.y_true.values, df[av.colunas_prob(df)].values, R.imagem),
            "lesao": (yl, Pl, R.lesao)}


def tarefa(chave, y, P, k, thr, idx):
    return chave, av.calc(y, P, k, thr), av.bootstrap(y, P, k, thr, idx)


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="test", choices=["test", "val"])
    ap.add_argument("--saida", default=str(config.RESULTADOS))
    a = ap.parse_args()
    conj, saida = a.conjunto, Path(a.saida)
    tab, fig = saida / "tabelas", saida / "figuras"
    for d in (tab, fig):
        d.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(config.DATA / "splits" / f"{'test' if conj == 'test' else 'val'}.csv")
    R = av.Reamostras(base.lesion_id.values)
    print(conj, len(base), "imagens;", len(R.lesoes), "lesões", flush=True)
    lim = pd.read_csv(config.RESULTADOS / "tabelas" / "limiares_validacao.csv")
    thr = lambda modelo, nivel, seed, origem="direto": (
        None if modelo.startswith("dummy") or nivel == 3 else float(
            lim[(lim.modelo == modelo) & (lim.nivel == nivel) & (lim.seed == seed) & (lim.origem == origem)].limiar.iloc[0]))
    PRD = carregar(conj, base)
    PRD.update(dummies(base))

    # ---- 1. métricas pontuais + bootstrap, modelo x nível x semente x unidade (em paralelo)
    tarefas, U = [], {}
    for (modelo, nivel, s), df in PRD.items():
        U[(modelo, nivel, s)] = unidades(df, R)
        for un, (y, P, idx) in U[(modelo, nivel, s)].items():
            tarefas.append((((modelo, nivel, s, un)), y, P, len(av.NOMES[nivel]), thr(modelo, nivel, s), idx))
    res = Parallel(n_jobs=config.MAX_CPUS)(delayed(tarefa)(*t) for t in tarefas)
    PT = {c: (pt, bt) for c, pt, bt in res}
    print("bootstrap base feito:", len(PT), flush=True)

    # semente mediana por nível (BACC por imagem no conjunto avaliado)
    med = {}
    for nivel in (1, 2, 3):
        b = {s: PT[("cnn", nivel, s, "imagem")][0]["bacc"] for s in config.SEMENTES_CNN}
        med[nivel] = sorted(b, key=b.get)[1]
    # CNN média das 3 sementes: média por reamostra
    for nivel in (1, 2, 3):
        for un in ("imagem", "lesao"):
            pts = [PT[("cnn", nivel, s, un)] for s in config.SEMENTES_CNN]
            pt = {m: float(np.mean([p[0][m] for p in pts])) for m in pts[0][0]}
            bt = {m: np.mean([p[1][m] for p in pts], axis=0) for m in pts[0][1]}
            PT[("cnn", nivel, "media3", un)] = (pt, bt)
    chave_cnn = lambda nivel: ("cnn", nivel, med[nivel])

    # ---- 2. metricas.csv (largo): valor, IC 95%
    linhas = []
    for (modelo, nivel, s, un), (pt, bt) in PT.items():
        k = len(av.NOMES[nivel])
        r = dict(modelo=modelo, nivel=nivel, nivel_nome=av.NIVEL_NOME[nivel], seed=str(s), semente_mediana=bool(modelo == "cnn" and s == med[nivel]),
                 unidade=un, n=len(U[("cnn", nivel, 42)][un][0]), limiar_congelado=thr(modelo, nivel, s if s != "media3" else 42) if s != "media3" else np.nan)
        for m, v in pt.items():
            nome = m
            if m.startswith("recall_"):
                nome = "recall_" + av.NOMES[nivel][int(m.split("_")[1])]
            lo, hi = av.ic95(bt[m])
            r[nome], r[nome + "_ic_inf"], r[nome + "_ic_sup"] = v, lo, hi
        if s == "media3":
            r["bacc_sd_sementes"] = float(np.std([PT[("cnn", nivel, x, un)][0]["bacc"] for x in config.SEMENTES_CNN], ddof=1))
        linhas.append(r)
    M = pd.DataFrame(linhas).sort_values(["nivel", "modelo", "unidade", "seed"]).reset_index(drop=True)
    M.to_csv(saida / "metricas.csv", index=False)
    json.dump({str(k): v for k, v in med.items()}, open(tab / "semente_mediana.json", "w"))
    print("semente mediana por nível:", med, flush=True)

    # tabela final compacta (seção 10.9): CNN = semente mediana, por imagem
    fin = []
    for nivel in (1, 2, 3):
        for modelo in ("svm", "rf", "cnn", "dummy_majoritario", "dummy_estratificado"):
            s = med[nivel] if modelo == "cnn" else 42
            rr = M[(M.modelo == modelo) & (M.nivel == nivel) & (M.seed == str(s)) & (M.unidade == "imagem")].iloc[0]
            f = lambda c: f"{rr[c]:.3f} [{rr[c + '_ic_inf']:.3f}; {rr[c + '_ic_sup']:.3f}]"
            d = dict(nivel=nivel, modelo=modelo + (f" (semente {s})" if modelo == "cnn" else ""), bacc_ic95=f("bacc"), bacc_ajustada=f"{rr.bacc_ajustada:.3f}", f1_macro=f"{rr.f1_macro:.3f}",
                     auc=f("auc"))
            if nivel < 3:
                d.update(bacc_no_limiar=f"{rr.bacc_limiar:.3f}", sensibilidade=f("sens_limiar"), especificidade=f("espec_limiar"), espec_com_sens85=f("espec_sens85"))
            fin.append(d)
    pd.DataFrame(fin).to_csv(tab / "tabela_final_teste.csv", index=False)

    # ---- 3. comparações pareadas (diferença de métrica, mesmas reamostragens) + McNemar
    comp = []
    def par(nivel, a, b, un, metrica):
        pa, ba = PT[a + (un,)]; pb, bb = PT[b + (un,)]
        d = ba[metrica] - bb[metrica]
        lo, hi = av.ic95(d)
        return dict(nivel=nivel, unidade=un, metrica=metrica, modelo_a=f"{a[0]}:{a[2]}", modelo_b=f"{b[0]}:{b[2]}",
                    valor_a=pa[metrica], valor_b=pb[metrica], diferenca=pa[metrica] - pb[metrica], ic_inf=lo, ic_sup=hi,
                    ic_exclui_zero=bool(lo > 0 or hi < 0))
    for nivel in (1, 2, 3):
        pares = [(("rf", nivel, 42), ("svm", nivel, 42)), (chave_cnn(nivel), ("rf", nivel, 42)), (chave_cnn(nivel), ("svm", nivel, 42)),
                 (("cnn", nivel, "media3"), ("rf", nivel, 42)), (("cnn", nivel, "media3"), ("svm", nivel, 42))]
        for sa, sb in ((42, 43), (42, 44), (43, 44)):
            pares.append((("cnn", nivel, sa), ("cnn", nivel, sb)))
        for a_, b_ in pares:
            for un in ("imagem", "lesao"):
                for m in (["bacc", "auc"] + (["bacc_limiar"] if nivel < 3 else [])):
                    comp.append(par(nivel, a_, b_, un, m))
    CP = pd.DataFrame(comp)
    # McNemar (níveis binários, no limiar congelado): acertos/erros pareados
    mc = []
    def acertos(modelo, nivel, s, un, origem="direto", colapso=False):
        df = PRD[(modelo, 3 if colapso else nivel, s)]
        y, P = (df.y_true.values, df[av.colunas_prob(df)].values) if un == "imagem" else av.agregar_lesao(df)
        if colapso:
            y = av.y_colapso(y, nivel)
        p = av.prob_positiva(P, nivel, colapso)
        return (p >= thr(modelo, nivel, s, origem)).astype(int) == y
    for nivel in (1, 2):
        pares = [(("rf", 42), ("svm", 42)), (("cnn", med[nivel]), ("rf", 42)), (("cnn", med[nivel]), ("svm", 42))]
        for (ma, sa), (mb, sb) in pares:
            for un in ("imagem", "lesao"):
                b, c, p = av.mcnemar_exato(acertos(ma, nivel, sa, un), acertos(mb, nivel, sb, un))
                mc.append(dict(nivel=nivel, unidade=un, modelo_a=f"{ma}:{sa}", modelo_b=f"{mb}:{sb}", so_a_acerta=b, so_b_acerta=c, p_mcnemar_exato=p))
    pd.DataFrame(mc).to_csv(tab / "mcnemar.csv", index=False)
    CP.to_csv(tab / "comparacoes_pareadas.csv", index=False)

    # ---- 4. experimento de colapso 7 -> binário (seção 10.5)
    col, colmc = [], []
    tc = []
    for modelo, ss in (("svm", [42]), ("rf", [42]), ("cnn", list(config.SEMENTES_CNN))):
        for s in ss:
            for nivel in (1, 2):
                for un in ("imagem", "lesao"):
                    y7, P7, idx = U[(modelo, 3, s)][un]
                    y = av.y_colapso(y7, nivel); p = av.prob_positiva(P7, nivel, True)
                    tc.append(((modelo, nivel, s, un), y, np.c_[1 - p, p], 2, thr(modelo, nivel, s, "colapso"), idx))
    CC = {c: (pt, bt) for c, pt, bt in Parallel(n_jobs=config.MAX_CPUS)(delayed(tarefa)(*t) for t in tc)}
    for nivel in (1, 2):
        for un in ("imagem", "lesao"):
            pts = [CC[("cnn", nivel, s, un)] for s in config.SEMENTES_CNN]
            CC[("cnn", nivel, "media3", un)] = ({m: float(np.mean([p[0][m] for p in pts])) for m in pts[0][0]},
                                                {m: np.mean([p[1][m] for p in pts], axis=0) for m in pts[0][1]})
    for (modelo, nivel, s, un), (pc, bc) in CC.items():
        pd_, bd = PT[(modelo, nivel, s, un)]
        for m in ("bacc", "bacc_limiar", "auc", "sens_limiar", "espec_limiar", "espec_sens85"):
            d = bc[m] - bd[m]; lo, hi = av.ic95(d)
            col.append(dict(nivel=nivel, modelo=modelo, seed=str(s), unidade=un, metrica=m, direto=pd_[m], colapso=pc[m],
                            diferenca_colapso_menos_direto=pc[m] - pd_[m], ic_inf=lo, ic_sup=hi, ic_exclui_zero=bool(lo > 0 or hi < 0),
                            limiar_colapso=thr(modelo, nivel, s, "colapso") if s != "media3" else np.nan))
    for modelo, ss in (("svm", [42]), ("rf", [42]), ("cnn", list(config.SEMENTES_CNN))):
        for s in ss:
            for nivel in (1, 2):
                for un in ("imagem", "lesao"):
                    b, c, p = av.mcnemar_exato(acertos(modelo, nivel, s, un, "colapso", True), acertos(modelo, nivel, s, un))
                    colmc.append(dict(nivel=nivel, modelo=modelo, seed=s, unidade=un, so_colapso_acerta=b, so_direto_acerta=c, p_mcnemar_exato=p))
    COL = pd.DataFrame(col); COL.to_csv(tab / "colapso.csv", index=False)
    pd.DataFrame(colmc).to_csv(tab / "colapso_mcnemar.csv", index=False)
    print("colapso feito", flush=True)

    # ---- 5. desempenho por coleção de origem e por dx_type (seção 4.3)
    sub = []
    tg = []
    for col_ in ("dataset", "dx_type"):
        for g, grp in base.groupby(col_):
            mask = (base[col_] == g).values
            for modelo, ss in (("svm", [42]), ("rf", [42]), ("cnn", list(config.SEMENTES_CNN))):
                for s in ss:
                    for nivel in (1, 2, 3):
                        y, P, idx = U[(modelo, nivel, s)]["imagem"]
                        tg.append(((col_, g, modelo, nivel, s), y, P, len(av.NOMES[nivel]), thr(modelo, nivel, s), idx, mask))
    def tarefa_sub(ch, y, P, k, th, idx, mask):
        m = mask
        return ch, av.calc(y[m], P[m], k, th), av.bootstrap(y, P, k, th, idx, m)
    SG = Parallel(n_jobs=config.MAX_CPUS)(delayed(tarefa_sub)(*t) for t in tg)
    for (col_, g, modelo, nivel, s), pt, bt in SG:
        mask = (base[col_] == g).values
        y = U[(modelo, nivel, s)]["imagem"][0][mask]
        r = dict(agrupador=col_, grupo=g, modelo=modelo, nivel=nivel, seed=s, n_imagens=int(mask.sum()),
                 n_lesoes=int(base.lesion_id[mask].nunique()), classes_presentes=int(len(np.unique(y))),
                 n_pos=int(y.sum()) if nivel < 3 else np.nan)
        for m in ("bacc", "bacc_ajustada", "auc") + (("sens_limiar", "espec_limiar", "bacc_limiar") if nivel < 3 else ()):
            lo, hi = av.ic95(bt[m]) if m in bt else (np.nan, np.nan)
            r[m], r[m + "_ic_inf"], r[m + "_ic_sup"] = pt.get(m, np.nan), lo, hi
        sub.append(r)
    SUB = pd.DataFrame(sub); SUB.to_csv(tab / "por_colecao.csv", index=False)
    pd.crosstab([base.dataset], base.dx).to_csv(tab / "composicao_conjunto_por_colecao.csv")
    pd.crosstab([base.dx_type], base.dx).to_csv(tab / "composicao_conjunto_por_dx_type.csv")
    print("subgrupos feitos", flush=True)

    # ---- 6. matrizes de confusão (contagem; binários no limiar congelado)
    mats, MC = [], {}
    for (modelo, nivel, s), df in PRD.items():
        if modelo.startswith("dummy"):
            continue
        k = len(av.NOMES[nivel]); y = df.y_true.values; Pm = df[av.colunas_prob(df)].values
        pred = (Pm[:, 1] >= thr(modelo, nivel, s)).astype(int) if nivel < 3 else Pm.argmax(1)
        C = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
        MC[(modelo, nivel, s)] = C
        for i in range(k):
            for j in range(k):
                mats.append(dict(modelo=modelo, nivel=nivel, seed=s, real=av.NOMES[nivel][i], previsto=av.NOMES[nivel][j], n=int(C[i, j]),
                                 proporcao_linha=C[i, j] / max(C[i].sum(), 1), regra="limiar congelado" if nivel < 3 else "argmax"))
    pd.DataFrame(mats).to_csv(tab / "matrizes_confusao.csv", index=False)

    # ---- 7. gatilhos de suspeita e sanidade (seção 10.6)
    gat = []
    for (modelo, nivel, s, un), (pt, bt) in PT.items():
        if un != "imagem" or modelo.startswith("dummy") or s == "media3":
            continue
        dm = PT[("dummy_majoritario", nivel, 42, "imagem")][0]["bacc"]; de = PT[("dummy_estratificado", nivel, 42, "imagem")][0]["bacc"]
        gat.append(dict(modelo=modelo, nivel=nivel, seed=s, bacc=pt["bacc"], auc=pt["auc"], bacc_dummy_majoritario=dm, bacc_dummy_estratificado=de,
                        supera_dummies=bool(pt["bacc"] > max(dm, de)),
                        ic_inf_acima_dummies=bool(av.ic95(bt["bacc"])[0] > max(dm, de)),
                        gatilho_bacc_nivel3_gt_090=bool(nivel == 3 and pt["bacc"] > 0.90),
                        gatilho_auc_nivel12_gt_097=bool(nivel < 3 and pt["auc"] > 0.97)))
    pd.DataFrame(gat).to_csv(tab / "gatilhos_sanidade.csv", index=False)

    # ---- 8. análise de erros com amostra fixa (seção 10.7): CNN de semente mediana, nível 3, semente 42
    df3 = PRD[("cnn", 3, med[3])].merge(base[["image_id", "dx", "dx_type", "dataset", "localization", "age", "sex"]], on="image_id")
    rng = np.random.RandomState(42)
    amostra = []
    for c, nome in enumerate(dados.CLASSES_7):
        for tipo, cond in (("acerto", df3.y_pred == c), ("erro", df3.y_pred != c)):
            idx = np.where((df3.y_true == c) & cond)[0]
            esc = np.sort(rng.choice(idx, min(5, len(idx)), replace=False)) if len(idx) else []
            for i in esc:
                r = df3.iloc[i]
                amostra.append(dict(classe_real=nome, tipo=tipo, image_id=r.image_id, lesion_id=r.lesion_id, previsto=dados.CLASSES_7[int(r.y_pred)],
                                    prob_real=r[f"prob_{nome}"], prob_prevista=r[f"prob_{dados.CLASSES_7[int(r.y_pred)]}"],
                                    dataset=r.dataset, dx_type=r.dx_type, localization=r.localization, n_acertos_disponiveis=int(((df3.y_true == c) & (df3.y_pred == c)).sum()),
                                    n_erros_disponiveis=int(((df3.y_true == c) & (df3.y_pred != c)).sum())))
    pd.DataFrame(amostra).to_csv(tab / "erros_amostra_fixa.csv", index=False)
    conf = []
    C = MC[("cnn", 3, med[3])]
    for i, ci in enumerate(dados.CLASSES_7):
        for j, cj in enumerate(dados.CLASSES_7):
            if i != j and C[i, j] > 0:
                conf.append(dict(real=ci, previsto=cj, n=int(C[i, j]), proporcao_da_classe_real=C[i, j] / C[i].sum()))
    pd.DataFrame(conf).sort_values("n", ascending=False).to_csv(tab / "erros_confusoes_principais.csv", index=False)

    # ---- 9. figuras
    figuras(PRD, PT, CC, M, MC, med, thr, SUB, amostra, fig, base)
    print("FIM", flush=True)


def figuras(PRD, PT, CC, M, MC, med, thr, SUB, amostra, fig, base):
    import matplotlib.image as mpimg
    # (a) matrizes de confusão normalizadas por linha: 3 modelos x 3 níveis
    f, ax = plt.subplots(3, 3, figsize=(13, 11.5))
    for r, nivel in enumerate((1, 2, 3)):
        for c, (modelo, s) in enumerate((("svm", 42), ("rf", 42), ("cnn", med[nivel]))):
            C = MC[(modelo, nivel, s)]; N = C / C.sum(1, keepdims=True); nomes = av.NOMES[nivel]
            a = ax[r, c]; a.imshow(N, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(nomes)):
                for j in range(len(nomes)):
                    a.text(j, i, f"{N[i, j]:.2f}\n({C[i, j]})", ha="center", va="center", fontsize=7 if nivel == 3 else 9,
                           color="white" if N[i, j] > 0.55 else "#222")
            a.set_xticks(range(len(nomes))); a.set_xticklabels(nomes, rotation=45, ha="right"); a.set_yticks(range(len(nomes))); a.set_yticklabels(nomes)
            a.set_xlabel("classe prevista"); a.set_ylabel("classe real")
            a.set_title(f"Nível {nivel}: {ROT[modelo]}" + (f" (semente {s})" if modelo == "cnn" else ""), fontsize=9)
    f.suptitle("Matrizes de confusão no teste, normalizadas por linha (contagens entre parênteses).\nNíveis 1 e 2 no limiar congelado da validação; nível 3 por argmax", y=0.995)
    f.tight_layout(); f.savefig(fig / "matrizes_confusao_teste.png"); plt.close(f)

    # (b) ROC dos níveis 1 e 2
    f, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, nivel in zip(ax, (1, 2)):
        for modelo, s, cor in (("svm", 42, COR["svm"]), ("rf", 42, COR["rf"]), ("cnn", med[nivel], COR["cnn"])):
            df = PRD[(modelo, nivel, s)]; y = df.y_true.values; p = df.iloc[:, df.columns.get_loc(av.colunas_prob(df)[1])].values
            fpr, tpr, _ = roc_curve(y, p)
            a.plot(fpr, tpr, color=cor, lw=1.6, label=f"{ROT[modelo]} (AUC {PT[(modelo, nivel, s, 'imagem')][0]['auc']:.3f})")
            t = thr(modelo, nivel, s); pr = p >= t
            a.plot(((pr) & (y == 0)).sum() / (y == 0).sum(), ((pr) & (y == 1)).sum() / (y == 1).sum(), "o", ms=7, mfc=cor, mec="white", mew=1.5)
        a.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--"); a.set_xlabel("1 − especificidade"); a.set_ylabel("sensibilidade")
        a.set_title(f"Nível {nivel}: {av.NIVEL_NOME[nivel]}"); a.legend(loc="lower right", frameon=False); a.set_aspect("equal")
    f.suptitle("Curvas ROC no teste. Os círculos marcam o limiar escolhido na validação")
    f.tight_layout(); f.savefig(fig / "roc_teste.png"); plt.close(f)

    # (c) BACC com IC 95% (por imagem), todos os modelos e níveis
    f, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, nivel in zip(ax, (1, 2, 3)):
        itens = [("svm", 42, "SVM"), ("rf", 42, "Random Forest"), ("cnn", med[nivel], f"CNN (sem. {med[nivel]})"), ("cnn", "media3", "CNN (média 3 sem.)")]
        for i, (modelo, s, rot) in enumerate(itens):
            pt, bt = PT[(modelo, nivel, s, "imagem")]; lo, hi = av.ic95(bt["bacc"])
            a.errorbar(pt["bacc"], i, xerr=[[pt["bacc"] - lo], [hi - pt["bacc"]]], fmt="o", color=COR[modelo], capsize=3, lw=1.6, ms=6)
        for nome, ls in (("dummy_majoritario", ":"),):
            a.axvline(PT[(nome, nivel, 42, "imagem")][0]["bacc"], color="#888", ls=ls, lw=1)
        a.set_yticks(range(len(itens))); a.set_yticklabels([i[2] for i in itens]); a.invert_yaxis(); a.set_xlabel("balanced accuracy"); a.set_title(f"Nível {nivel}")
    f.suptitle("Balanced accuracy no teste, por imagem, com IC 95% (bootstrap de lesões). Linha pontilhada: classe majoritária")
    f.tight_layout(); f.savefig(fig / "bacc_ic_teste.png"); plt.close(f)

    # (d) por coleção de origem
    S = SUB[(SUB.agrupador == "dataset")]
    f, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cols = sorted(S.grupo.unique())
    for a, nivel in zip(ax, (1, 2, 3)):
        w = 0.2
        for i, (modelo, cor) in enumerate((("svm", COR["svm"]), ("rf", COR["rf"]), ("cnn", COR["cnn"]))):
            vals = []
            for g in cols:
                q = S[(S.grupo == g) & (S.modelo == modelo) & (S.nivel == nivel)]
                vals.append(q.bacc.mean())
            a.bar(np.arange(len(cols)) + (i - 1) * w, vals, w * 0.9, color=cor, label=ROT[modelo] + (" (média 3 sem.)" if modelo == "cnn" else ""))
        a.set_xticks(range(len(cols))); a.set_xticklabels([f"{g}\n(n={int(S[S.grupo == g].n_imagens.iloc[0])})" for g in cols], fontsize=7)
        a.set_ylabel("balanced accuracy"); a.set_title(f"Nível {nivel}"); a.set_ylim(0, 1)
    ax[0].legend(frameon=False, fontsize=7)
    f.suptitle("Balanced accuracy no teste por coleção de origem (só as classes presentes em cada coleção entram na média)")
    f.tight_layout(); f.savefig(fig / "por_colecao_teste.png"); plt.close(f)

    # (e) colapso: BACC no limiar e AUC, direto x colapso, semente mediana e média
    f, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, nivel in zip(ax, (1, 2)):
        xs, lab = [], []
        for i, (modelo, s) in enumerate((("svm", 42), ("rf", 42), ("cnn", "media3"))):
            for j, (tipo, tab_) in enumerate((("direto", PT), ("colapso 7→2", CC))):
                pt, bt = tab_[(modelo, nivel, s, "imagem")]; lo, hi = av.ic95(bt["bacc_limiar"])
                x = i + (j - 0.5) * 0.3
                a.errorbar(x, pt["bacc_limiar"], yerr=[[pt["bacc_limiar"] - lo], [hi - pt["bacc_limiar"]]], fmt="o" if j == 0 else "s",
                           color=COR[modelo] if j == 0 else "#555", capsize=3, lw=1.5, ms=6, label=tipo if i == 0 else None)
        a.set_xticks(range(3)); a.set_xticklabels(["SVM", "Random Forest", "CNN (média 3 sem.)"]); a.set_ylabel("balanced accuracy no limiar congelado")
        a.set_title(f"Nível {nivel}: {av.NIVEL_NOME[nivel]}"); a.legend(frameon=False)
    f.suptitle("Experimento de colapso: modelo treinado em 7 classes (quadrado) contra modelo treinado direto no binário (círculo), com IC 95%")
    f.tight_layout(); f.savefig(fig / "colapso_teste.png"); plt.close(f)

    # (f) amostra fixa da análise de erros
    A = pd.DataFrame(amostra)
    nl = len(dados.CLASSES_7)
    f, ax = plt.subplots(nl, 10, figsize=(20, 2.25 * nl))
    for i, c in enumerate(dados.CLASSES_7):
        for t, tipo in enumerate(("acerto", "erro")):
            q = A[(A.classe_real == c) & (A.tipo == tipo)]
            for j in range(5):
                a = ax[i, t * 5 + j]; a.axis("off")
                if j < len(q):
                    r = q.iloc[j]; im = mpimg.imread(config.DATA / "processed" / "images" / f"{r.image_id}.png")
                    a.imshow(im); a.set_title(f"{tipo}: real {c}\nprev. {r.previsto} ({r.prob_prevista:.2f})", fontsize=7,
                                              color="#222" if tipo == "acerto" else "#B2182B")
    f.suptitle("Amostra fixa (semente 42): 5 acertos e 5 erros por classe, CNN de semente mediana, nível 3", y=0.995)
    f.tight_layout(); f.savefig(fig / "erros_amostra_fixa.png", dpi=90); plt.close(f)


if __name__ == "__main__":
    main()
