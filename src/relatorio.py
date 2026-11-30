"""Funções da Sessão 5: leem só `results/` (e os CSV de divisão, para contagens) e devolvem
tabelas e figuras para o notebook e para o relatório. Nada aqui treina ou altera modelo.

Todo número exibido vem de `results/metricas.csv` e de `results/tabelas/`.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "results"
TAB = RES / "tabelas"
FIG = RES / "figuras"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEMENTE_MEDIANA = {1: 43, 2: 43, 3: 42}  # results/tabelas/semente_mediana.json
NOME_NIVEL = {1: "Nível 1 (melanoma vs resto)", 2: "Nível 2 (maligno vs benigno)", 3: "Nível 3 (7 classes)"}


# ---------- formatação ----------
def f(x, n=3):
    """Número no formato brasileiro (vírgula decimal); NaN vira 'n.d.'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n.d."
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def fs(x, n=3):
    """Como `f`, com sinal explícito (para diferenças)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n.d."
    s = f(abs(x), n)
    return ("+" if x >= 0 else "−") + s


def ic(v, lo, hi, n=3):
    return f"{f(v, n)} [{f(lo, n)}; {f(hi, n)}]"


def ics(v, lo, hi, n=3):
    return f"{fs(v, n)} [{fs(lo, n)}; {fs(hi, n)}]"


def _ler(nome):
    return pd.read_csv(TAB / nome)


def _metricas():
    return pd.read_csv(RES / "metricas.csv")


def _linha(m, modelo, nivel, seed, unidade="imagem"):
    q = m[(m.modelo == modelo) & (m.nivel == nivel) & (m.seed.astype(str) == str(seed)) & (m.unidade == unidade)]
    assert len(q) == 1, (modelo, nivel, seed, unidade, len(q))
    return q.iloc[0]


# ---------- dados ----------
def t_classes():
    div = _ler("divisao_contagem_por_classe.csv").set_index("dx")
    info = {
        "nv": ("nevo melanocítico", "benigna"),
        "mel": ("melanoma", "maligna"),
        "bkl": ("lesões benignas tipo ceratose", "benigna"),
        "bcc": ("carcinoma basocelular", "maligna"),
        "akiec": ("ceratose actínica / carcinoma intraepitelial", "maligna ou pré-maligna"),
        "vasc": ("lesões vasculares", "benigna"),
        "df": ("dermatofibroma", "benigna"),
    }
    linhas = []
    for c in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]:
        tot = int(div.loc[c].sum())
        linhas.append([c, info[c][0], info[c][1], tot, int(div.loc[c, "train"]), int(div.loc[c, "val"]), int(div.loc[c, "test"])])
    d = pd.DataFrame(linhas, columns=["Sigla", "Lesão", "Natureza", "Imagens", "Treino", "Validação", "Teste"])
    tot = pd.DataFrame([["Total", "", "", d.Imagens.sum(), d.Treino.sum(), d["Validação"].sum(), d.Teste.sum()]], columns=d.columns)
    return pd.concat([d, tot], ignore_index=True)


def _pct(contagem, indice):
    d = _ler(contagem).set_index(indice)
    cl = [c for c in CLASSES]
    tot = d["total"]
    out = d[cl].div(tot, axis=0) * 100
    out = out.map(lambda v: f(v, 1))
    out.insert(0, "n", tot.astype(int))
    return out.reset_index()


def t_atalho_dataset():
    return _pct("atalho_dataset_x_dx_contagem.csv", "dataset").rename(columns={"dataset": "Coleção"})


def t_atalho_dxtype():
    return _pct("atalho_dx_type_x_dx_contagem.csv", "dx_type").rename(columns={"dx_type": "Confirmação"})


# ---------- segmentação ----------
def t_segmentacao():
    fal = _ler("segmentacao_falhas_por_classe.csv").set_index("dx")
    dj = pd.read_csv(TAB / "segmentacao_dice_jaccard_por_classe.csv", header=None, skiprows=3,
                     names=["dx", "dice_media", "dice_mediana", "jac_media", "jac_mediana"]).set_index("dx")
    linhas = []
    for c in CLASSES:
        linhas.append([c, int(fal.loc[c, "count"]), int(fal.loc[c, "sum"]), f(fal.loc[c, "taxa"] * 100, 1) + "%",
                       f(dj.loc[c, "dice_media"]), f(dj.loc[c, "dice_mediana"])])
    s, n = fal["sum"].sum(), fal["count"].sum()
    linhas.append(["Total", int(n), int(s), f(s / n * 100, 1) + "%", "", ""])
    return pd.DataFrame(linhas, columns=["Classe", "Imagens (treino+val)", "Falhas", "Taxa de falha", "Dice médio", "Dice mediano"])


# ---------- validação ----------
def t_validacao():
    d = _ler("classico_vs_cnn_validacao.csv")
    linhas = []
    for _, r in d.iterrows():
        nome = "CNN (média ± dp, 3 sementes)" if r.modelo.startswith("CNN") else r.modelo
        if r.modelo.startswith("CNN"):
            b = f"{f(r.bacc_img)} ± {f(r.bacc_img_dp)}"
            bl = f"{f(r.bacc_lesao)} ± {f(r.bacc_lesao_dp)}"
        else:
            b, bl = f(r.bacc_img), f(r.bacc_lesao)
        linhas.append([int(r.nivel), nome, b, f(r.bacc_aj), bl, f(r.auc)])
    return pd.DataFrame(linhas, columns=["Nível", "Modelo", "BACC por imagem", "BACC ajustada", "BACC por lesão", "AUC"])


def _cfg(txt):
    import ast
    d = ast.literal_eval(txt)
    return ", ".join(f"{k} = {str(v).replace('.', ',')}" for k, v in d.items())


def t_hiperparametros():
    d = _ler("classico_resumo_validacao.csv")
    d = d[d.modelo.isin(["svm", "rf"])]
    return pd.DataFrame({"Nível": d.nivel.astype(int), "Modelo": d.modelo.map({"svm": "SVM (RBF)", "rf": "Random Forest"}),
                         "Configuração escolhida": d.cfg.map(_cfg), "BACC na validação": d.bacc_val.map(f)}).reset_index(drop=True)


def t_cnn_treino():
    d = _ler("cnn_resumo_validacao.csv")
    return pd.DataFrame({"Nível": d.nivel, "Semente": d.seed, "BACC na validação": d.bacc_val.map(f), "AUC (validação)": d.auc_val.map(f),
                         "Melhor época": d.melhor_epoca, "Época em que parou": d.ultima_epoca, "Segundos de treino": d.segundos_treino.round(0).astype(int)})


def t_v1_v2():
    d = pd.read_csv(TAB / "cnn_comparacao_v1_v2_resumo.csv", header=None, skiprows=3)
    # colunas: nivel, depois pares (média, dp) na ordem do cabeçalho
    nomes = ["bacc_v1_4090", "bacc_v1_t4", "dif_gpu", "dif_aug", "bacc_v1", "bacc_v2", "lesao_v1", "lesao_v2", "auc_v1", "auc_v2"]
    linhas = []
    for _, r in d.iterrows():
        v = {n: (r[1 + 2 * i], r[2 + 2 * i]) for i, n in enumerate(nomes)}
        linhas.append([int(r[0]), f"{f(v['bacc_v1_4090'][0])} ± {f(v['bacc_v1_4090'][1])}", f"{f(v['bacc_v1_t4'][0])} ± {f(v['bacc_v1_t4'][1])}",
                       f"{f(v['bacc_v2'][0])} ± {f(v['bacc_v2'][1])}", fs(v["dif_gpu"][0]), fs(v["dif_aug"][0])])
    return pd.DataFrame(linhas, columns=["Nível", "v1 (RTX 4090)", "v1 (T4)", "v2 (T4, oficial)", "Efeito da GPU", "Efeito da augmentation (v2 − v1)"])


# ---------- teste ----------
def t_final_binarios():
    d = _ler("tabela_final_teste.csv")
    d = d[d.nivel.isin([1, 2])]
    out = d[["nivel", "modelo", "bacc_ic95", "bacc_ajustada", "f1_macro", "auc", "bacc_no_limiar", "sensibilidade", "especificidade"]].copy()
    out["modelo"] = out.modelo.map(_nome_modelo)
    for c in ["bacc_ajustada", "f1_macro"]:
        out[c] = out[c].map(f)
    nd = lambda c: out[c].astype(str).str.replace(".", ",", regex=False).replace({"nan [nan; nan]": "n.d.", "nan": "n.d."})
    out["bacc_no_limiar"] = out.bacc_no_limiar.map(f)
    for c in ["bacc_ic95", "auc", "sensibilidade", "especificidade"]:
        out[c] = nd(c)
    out.columns = ["Nível", "Modelo", "BACC [IC 95%]", "BACC ajustada", "F1 macro", "AUC [IC 95%]", "BACC no limiar", "Sensibilidade [IC 95%]", "Especificidade [IC 95%]"]
    return out.reset_index(drop=True)


def t_final_nivel3():
    d = _ler("tabela_final_teste.csv")
    d = d[d.nivel == 3]
    out = d[["modelo", "bacc_ic95", "bacc_ajustada", "f1_macro", "auc"]].copy()
    out["modelo"] = out.modelo.map(_nome_modelo)
    out["bacc_ajustada"] = out.bacc_ajustada.map(f)
    out["f1_macro"] = out.f1_macro.map(f)
    out["bacc_ic95"] = out.bacc_ic95.str.replace(".", ",", regex=False)
    out["auc"] = out.auc.str.replace(".", ",", regex=False)
    out.columns = ["Modelo", "BACC [IC 95%]", "BACC ajustada", "F1 macro", "AUC macro OvR [IC 95%]"]
    return out.reset_index(drop=True)


def _nome_modelo(s):
    s = str(s)
    if s.startswith("cnn"):
        return "CNN " + s.replace("cnn ", "").replace("(semente", "(sem.")
    return {"svm": "SVM", "rf": "Random Forest", "dummy_majoritario": "Dummy (maioria)", "dummy_estratificado": "Dummy (estratificado)"}.get(s, s)


def t_formulacoes():
    """BACC e BACC ajustada por nível e modelo (teste, por imagem)."""
    m = _metricas()
    linhas = []
    for nome, mod in [("SVM", "svm"), ("Random Forest", "rf"), ("CNN (sem. mediana)", "cnn")]:
        l = [nome]
        for n in (1, 2, 3):
            r = _linha(m, mod, n, SEMENTE_MEDIANA[n] if mod == "cnn" else 42)
            l += [f(r.bacc), f(r.bacc_ajustada)]
        linhas.append(l)
    r = []
    for n in (1, 2, 3):
        x = _linha(m, "cnn", n, "media3")
        r += [f(x.bacc), f(x.bacc_ajustada)]
    linhas.append(["CNN (média das 3 sementes)"] + r)
    cols = pd.MultiIndex.from_tuples([("Nível 1", "BACC"), ("Nível 1", "ajustada"), ("Nível 2", "BACC"), ("Nível 2", "ajustada"), ("Nível 3", "BACC"), ("Nível 3", "ajustada")])
    d = pd.DataFrame([l[1:] for l in linhas], columns=cols)
    d.insert(0, "Modelo", [l[0] for l in linhas])
    return d


def t_formulacoes_plana():
    d = t_formulacoes()
    d.columns = ["Modelo"] + [f"{a}, {b}" for a, b in d.columns[1:]]
    return d


def t_imagem_lesao():
    m = _metricas()
    linhas = []
    for n in (1, 2, 3):
        for nome, mod, sd in [("SVM", "svm", 42), ("Random Forest", "rf", 42), ("CNN (sem. mediana)", "cnn", SEMENTE_MEDIANA[n])]:
            a, b = _linha(m, mod, n, sd, "imagem"), _linha(m, mod, n, sd, "lesao")
            linhas.append([n, nome, ic(a.bacc, a.bacc_ic_inf, a.bacc_ic_sup), ic(b.bacc, b.bacc_ic_inf, b.bacc_ic_sup)])
    return pd.DataFrame(linhas, columns=["Nível", "Modelo", "BACC por imagem [IC 95%]", "BACC por lesão [IC 95%]"])


def t_recall_classes():
    m = _metricas()
    linhas = []
    for c in CLASSES:
        l = [c]
        for mod, sd in [("svm", 42), ("rf", 42), ("cnn", 42)]:
            r = _linha(m, mod, 3, sd)
            l.append(ic(r[f"recall_{c}"], r[f"recall_{c}_ic_inf"], r[f"recall_{c}_ic_sup"], 2))
        linhas.append(l)
    n = _ler("divisao_contagem_por_classe.csv").set_index("dx").test
    d = pd.DataFrame(linhas, columns=["Classe", "SVM", "Random Forest", "CNN (sem. 42, mediana)"])
    d.insert(1, "n no teste", [int(n[c]) for c in CLASSES])
    return d


def t_recall_melanoma_binario():
    m = _metricas()
    linhas = []
    for nome, mod, sd in [("SVM", "svm", 42), ("Random Forest", "rf", 42), ("CNN (sem. 43)", "cnn", 43)]:
        r = _linha(m, mod, 1, sd)
        l = _linha(m, mod, 3, 42 if mod != "cnn" else 42)
        linhas.append([nome, f(r.recall_melanoma, 2), f(r.sens_limiar, 2), f(r.espec_limiar, 2), f(l.recall_mel, 2)])
    return pd.DataFrame(linhas, columns=["Modelo", "Recall de melanoma, nível 1, limiar 0,5", "Sensibilidade, nível 1, limiar congelado", "Especificidade, nível 1, limiar congelado", "Recall de melanoma, nível 3"])


def t_limiares():
    m = _metricas()
    lim = _ler("limiares_validacao.csv")
    lim = lim[lim.origem == "direto"]
    linhas = []
    for _, r in lim.iterrows():
        mod, n, s = r.modelo, int(r.nivel), int(r.seed)
        t = _linha(m, mod, n, s)
        linhas.append([n, {"svm": "SVM", "rf": "Random Forest", "cnn": "CNN"}[mod], s, "sens ≥ 0,85" if n == 1 else "Youden", f(r.limiar, 3),
                       f(r.sens_val, 3), f(r.espec_val, 3), f(t.sens_limiar, 3), f(t.espec_limiar, 3)])
    return pd.DataFrame(linhas, columns=["Nível", "Modelo", "Semente", "Regra", "Limiar", "Sens. val.", "Espec. val.", "Sens. teste", "Espec. teste"])


def _par(m_a, m_b):
    return f"{m_a} − {m_b}"


def t_pareadas():
    d = _ler("comparacoes_pareadas.csv")
    linhas = []
    nome = lambda s: {"svm": "SVM", "rf": "Random Forest", "cnn": "CNN"}[s.split(":")[0]] + ("" if s.startswith(("svm", "rf")) else f" ({'média' if 'media' in s else 'sem. ' + s.split(':')[1]})")
    for n in (1, 2, 3):
        sm = SEMENTE_MEDIANA[n]
        pares = [(f"rf:42", "svm:42"), (f"cnn:{sm}", "rf:42"), (f"cnn:{sm}", "svm:42"), ("cnn:media3", "rf:42"), ("cnn:media3", "svm:42")]
        for a, b in pares:
            l = [n, f"{nome(a)} − {nome(b)}"]
            for met in ["bacc", "bacc_limiar", "auc"]:
                q = d[(d.nivel == n) & (d.unidade == "imagem") & (d.modelo_a == a) & (d.modelo_b == b) & (d.metrica == met)]
                if q.empty:
                    l.append("n.a.")
                else:
                    r = q.iloc[0]
                    l.append(ics(r.diferenca, r.ic_inf, r.ic_sup) + (" *" if r.ic_exclui_zero else ""))
            linhas.append(l)
    return pd.DataFrame(linhas, columns=["Nível", "Diferença (A − B)", "BACC (arg.)", "BACC no limiar", "AUC"])


def t_pareadas_lesao():
    d = _ler("comparacoes_pareadas.csv")
    linhas = []
    for n in (1, 2, 3):
        sm = SEMENTE_MEDIANA[n]
        for a, b, nm in [(f"cnn:{sm}", "rf:42", "CNN − Random Forest"), (f"cnn:{sm}", "svm:42", "CNN − SVM"), ("rf:42", "svm:42", "Random Forest − SVM")]:
            q = d[(d.nivel == n) & (d.unidade == "lesao") & (d.modelo_a == a) & (d.modelo_b == b) & (d.metrica == "bacc")].iloc[0]
            linhas.append([n, nm + " (CNN sem. %d)" % sm if a.startswith("cnn") else nm, ics(q.diferenca, q.ic_inf, q.ic_sup) + (" *" if q.ic_exclui_zero else "")])
    return pd.DataFrame(linhas, columns=["Nível", "Diferença de BACC por lesão (A − B)", "Diferença [IC 95%]"])


def t_sementes():
    m = _metricas()
    linhas = []
    for n in (1, 2, 3):
        l = [n]
        for s in (42, 43, 44):
            r = _linha(m, "cnn", n, s)
            l.append(ic(r.bacc, r.bacc_ic_inf, r.bacc_ic_sup))
        a = _linha(m, "cnn", n, "media3")
        l.append(f"{f(a.bacc)} ± {f(a.bacc_sd_sementes)}")
        linhas.append(l)
    return pd.DataFrame(linhas, columns=["Nível", "Semente 42", "Semente 43", "Semente 44", "Média ± dp"])


def t_sementes_pareadas():
    d = _ler("comparacoes_pareadas.csv")
    q = d[(d.unidade == "imagem") & (d.metrica == "bacc") & d.modelo_a.str.startswith("cnn:4") & d.modelo_b.str.startswith("cnn:4")]
    linhas = [[int(r.nivel), f"{r.modelo_a.split(':')[1]} − {r.modelo_b.split(':')[1]}", ics(r.diferenca, r.ic_inf, r.ic_sup) + (" *" if r.ic_exclui_zero else "")] for _, r in q.iterrows()]
    return pd.DataFrame(linhas, columns=["Nível", "Sementes (A − B)", "Diferença de BACC por imagem [IC 95%]"])


def t_mcnemar():
    d = _ler("mcnemar.csv")
    def p(x):
        return "< 0,001" if x < 0.001 else f(x, 3)
    linhas = []
    for (n, a, b), g in d.groupby(["nivel", "modelo_a", "modelo_b"], sort=False):
        i, l = g[g.unidade == "imagem"].iloc[0], g[g.unidade == "lesao"].iloc[0]
        nm = lambda s: {"svm": "SVM", "rf": "Random Forest", "cnn": "CNN"}[s.split(":")[0]]
        linhas.append([int(n), f"{nm(a)} × {nm(b)}", f"{int(i.so_a_acerta)} / {int(i.so_b_acerta)}", p(i.p_mcnemar_exato), f"{int(l.so_a_acerta)} / {int(l.so_b_acerta)}", p(l.p_mcnemar_exato)])
    return pd.DataFrame(linhas, columns=["Nível", "Par (A × B)", "Só A acerta / só B acerta (imagem)", "p por imagem", "Só A / só B (lesão)", "p por lesão"])


def t_colapso():
    d = _ler("colapso.csv")
    linhas = []
    nm = {"svm": "SVM", "rf": "Random Forest", "cnn": "CNN"}
    for n in (1, 2):
        for mod, sd in [("svm", "42"), ("rf", "42"), ("cnn", "media3")]:
            l = [n, nm[mod] + (" (média das 3 sementes)" if mod == "cnn" else "")]
            for un, met in [("imagem", "bacc_limiar"), ("imagem", "auc"), ("lesao", "bacc_limiar"), ("imagem", "bacc")]:
                r = d[(d.nivel == n) & (d.modelo == mod) & (d.seed.astype(str) == sd) & (d.unidade == un) & (d.metrica == met)].iloc[0]
                l.append(f"{f(r.direto)} → {f(r.colapso)}: " + ics(r.diferenca_colapso_menos_direto, r.ic_inf, r.ic_sup) + (" *" if r.ic_exclui_zero else ""))
            linhas.append(l)
    return pd.DataFrame(linhas, columns=["Nível", "Modelo", "BACC no limiar, imagem", "AUC, imagem", "BACC no limiar, lesão", "BACC a 0,5 (sem limiar), imagem"])


def t_colapso_sementes():
    d = _ler("colapso.csv")
    linhas = []
    for n in (1, 2):
        for s in ("42", "43", "44"):
            r = d[(d.nivel == n) & (d.modelo == "cnn") & (d.seed.astype(str) == s) & (d.unidade == "imagem") & (d.metrica == "bacc_limiar")].iloc[0]
            linhas.append([n, s, f(r.direto), f(r.colapso), ics(r.diferenca_colapso_menos_direto, r.ic_inf, r.ic_sup) + (" *" if r.ic_exclui_zero else "")])
    return pd.DataFrame(linhas, columns=["Nível", "Semente", "Direto", "Colapso", "Colapso − direto [IC 95%]"])


def t_colecao():
    d = _ler("por_colecao.csv")
    d = d[d.agrupador == "dataset"]
    linhas = []
    for g in ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]:
        for n in (1, 2, 3):
            l = [g, n]
            q0 = d[(d.grupo == g) & (d.nivel == n)].iloc[0]
            l += [int(q0.n_imagens), "n.a." if n == 3 else int(q0.n_pos)]
            for mod, sd in [("svm", 42), ("rf", 42), ("cnn", SEMENTE_MEDIANA[n])]:
                r = d[(d.grupo == g) & (d.nivel == n) & (d.modelo == mod) & (d.seed.astype(str) == str(sd))].iloc[0]
                l.append(ic(r.bacc, r.bacc_ic_inf, r.bacc_ic_sup, 2))
            linhas.append(l)
    return pd.DataFrame(linhas, columns=["Coleção", "Nível", "Imagens", "Positivos", "SVM", "Random Forest", "CNN (sem. mediana)"])


def t_dxtype():
    d = _ler("por_colecao.csv")
    d = d[(d.agrupador == "dx_type") & (d.nivel == 3)]
    linhas = []
    for g in ["histo", "follow_up", "consensus", "confocal"]:
        q0 = d[d.grupo == g].iloc[0]
        l = [g, int(q0.n_imagens), q0.classes_presentes]
        for mod, sd in [("svm", 42), ("rf", 42), ("cnn", 42)]:
            r = d[(d.grupo == g) & (d.modelo == mod) & (d.seed.astype(str) == str(sd))].iloc[0]
            l.append(ic(r.bacc, r.bacc_ic_inf, r.bacc_ic_sup, 2))
        linhas.append(l)
    return pd.DataFrame(linhas, columns=["Confirmação", "Imagens", "Classes presentes", "SVM", "Random Forest", "CNN (sem. 42)"])


def t_composicao_teste():
    d = _ler("composicao_conjunto_por_colecao.csv")
    d["Total"] = d[CLASSES].sum(axis=1)
    return d.rename(columns={"dataset": "Coleção"})


def t_confusoes():
    d = _ler("erros_confusoes_principais.csv").head(8)
    return pd.DataFrame({"Classe real": d.real, "Prevista": d.previsto, "Imagens": d.n, "% da classe real": (d.proporcao_da_classe_real * 100).map(lambda v: f(v, 1))})


def t_erros_amostra():
    e = _ler("erros_amostra_fixa.csv")
    linhas = []
    for c in CLASSES:
        q = e[e.classe_real == c]
        linhas.append([c, int((q.tipo == "acerto").sum()), int((q.tipo == "erro").sum()), int(q.n_acertos_disponiveis.iloc[0]), int(q.n_erros_disponiveis.iloc[0])])
    return pd.DataFrame(linhas, columns=["Classe", "Acertos na amostra", "Erros na amostra", "Acertos no teste", "Erros no teste"])


def t_sanidade():
    d = _ler("gatilhos_sanidade.csv")
    return pd.DataFrame({"Nível": d.nivel, "Modelo": d.modelo.map(str.upper), "Semente": d.seed, "BACC": d.bacc.map(f), "AUC": d.auc.map(f),
                         "Supera os dois Dummy": d.supera_dummies.map({True: "sim", False: "não"}),
                         "IC inferior acima dos Dummy": d.ic_inf_acima_dummies.map({True: "sim", False: "não"}),
                         "Gatilho (BACC nível 3 > 0,90 ou AUC nível 1 e 2 > 0,97)": (d.gatilho_bacc_nivel3_gt_090 | d.gatilho_auc_nivel12_gt_097).map({True: "sim", False: "não"})})


# ---------- figuras geradas ----------
def fig_classes():
    d = t_classes().iloc[:-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(d.Sigla, d.Imagens, color="#0072B2")
    for i, v in enumerate(d.Imagens):
        ax.text(i, v + 80, f"{int(v):,}".replace(",", "."), ha="center", fontsize=9)
    ax.set_xlabel("Classe (dx)")
    ax.set_ylabel("Número de imagens")
    ax.set_title("Distribuição das 7 classes no HAM10000 (10.015 imagens)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_preproc(ids=None):
    """Antes (JPG original) e depois (PNG tratado) para imagens de treino: poucos pelos e muitos pelos."""
    from PIL import Image
    tr = pd.read_csv(RAIZ / "data" / "splits" / "train.csv")
    fr = pd.read_csv(TAB / "preprocessamento_fracao_pelos.csv").merge(tr[["image_id"]], on="image_id").sort_values("frac_pelo").reset_index(drop=True)
    if ids is None:
        sel = [fr.iloc[int(len(fr) * q)] for q in (0.10, 0.50, 0.97)]
    else:
        sel = [fr[fr.image_id == i].iloc[0] for i in ids]
    fig, ax = plt.subplots(2, len(sel), figsize=(3.6 * len(sel), 5.6))
    for j, r in enumerate(sel):
        a = Image.open(RAIZ / "data" / "raw" / "images" / f"{r.image_id}.jpg")
        b = Image.open(RAIZ / "data" / "processed" / "images" / f"{r.image_id}.png")
        ax[0, j].imshow(a)
        ax[1, j].imshow(b)
        ax[0, j].set_title(f"{r.image_id}\nfração de pelos {f(r.frac_pelo * 100, 1)}%", fontsize=9)
        ax[0, j].set_ylabel("original" if j == 0 else "")
        ax[1, j].set_ylabel("tratada" if j == 0 else "")
        for k in (0, 1):
            ax[k, j].set_xticks([])
            ax[k, j].set_yticks([])
    ax[0, 0].set_ylabel("original (JPG)")
    ax[1, 0].set_ylabel("tratada (PNG)")
    fig.suptitle("Pré-processamento: remoção de pelos (DullRazor) e correção de cor (Shades of Gray)", fontsize=11)
    fig.tight_layout()
    return fig


def fig_curvas():
    """BACC de validação por época, por nível e semente (histórico salvo no treino)."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    cor = {42: "#0072B2", 43: "#D55E00", 44: "#009E73"}
    for k, n in enumerate((1, 2, 3)):
        for s in (42, 43, 44):
            h = pd.read_csv(TAB / f"cnn_historico_nivel{n}_seed{s}.csv")
            ax[k].plot(h.epoca, h.bacc_val, color=cor[s], label=f"semente {s}")
            ib = h.bacc_val.iloc[2:].idxmax()
            ax[k].plot(h.epoca[ib], h.bacc_val[ib], "o", color=cor[s])
        ax[k].axvline(2.5, color="gray", ls=":", lw=1)
        ax[k].set_title(NOME_NIVEL[n], fontsize=10)
        ax[k].set_xlabel("época (a linha pontilhada separa as duas etapas)")
        ax[k].spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("BACC na validação")
    ax[0].legend(fontsize=8)
    fig.suptitle("Curvas de treino da CNN: BACC de validação por época (círculo: melhor época)", fontsize=11)
    fig.tight_layout()
    return fig


def mostrar_png(nome, largura=None):
    from IPython.display import Image, display
    display(Image(filename=str(FIG / nome), width=largura))


def mostrar(df):
    """Exibe uma tabela no notebook, sem o índice."""
    from IPython.display import HTML, display
    display(HTML(df.to_html(index=False, escape=False, border=0, classes="tabela-rel")))


def mostrar_fig(fig):
    """Exibe uma figura do matplotlib no notebook (o backend deste módulo é Agg)."""
    import io

    from IPython.display import Image, display
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))
