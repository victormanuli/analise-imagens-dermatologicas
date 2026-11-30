"""Métricas a partir dos arquivos de predição (seção 10.1), bootstrap de lesões, limiares e testes pareados (Sessão 4).

Tudo é calculado de `results/predicoes/<modelo>_nivel<N>_seed<S>_<conjunto>.csv`. Regra de decisão única: argmax de
`prob_*` (nos binários, limiar 0,5 de partida; limiar congelado da validação, seção 10.4, quando indicado).
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.metrics import balanced_accuracy_score, roc_curve

from . import config

PRED = config.RESULTADOS / "predicoes"
CLASSES_7 = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NOMES = {1: ["resto", "melanoma"], 2: ["benigno", "maligno"], 3: CLASSES_7}
NIVEL_NOME = {1: "melanoma vs resto", 2: "maligno vs benigno", 3: "7 classes"}
SEMENTES_CNN = config.SEMENTES_CNN
N_BOOT = 1000
SEMENTE_BOOT = 42
SENS_ALVO = 0.85


# ---------------------------------------------------------------- leitura e agregação
def colunas_prob(df):
    return [c for c in df.columns if c.startswith("prob_")]


def ler_pred(modelo, nivel, seed, conjunto):
    return pd.read_csv(PRED / f"{modelo}_nivel{nivel}_seed{seed}_{conjunto}.csv")


def y_argmax(df):
    return df[colunas_prob(df)].values.argmax(1)


def agregar_lesao(df):
    """Média das probabilidades das fotos de cada lesão (seção 6.3). Ordem: lesion_id ordenado."""
    cols = colunas_prob(df)
    g = df.groupby("lesion_id", sort=True)
    assert g.y_true.nunique().max() == 1
    return g.y_true.first().values, g[cols].mean().values


def bacc_imagem(df, ajustada=False):
    return balanced_accuracy_score(df.y_true, y_argmax(df), adjusted=ajustada)


def bacc_lesao(df, ajustada=False):
    y, P = agregar_lesao(df)
    return balanced_accuracy_score(y, P.argmax(1), adjusted=ajustada)


# ---------------------------------------------------------------- limiares (seção 10.4)
def limiar_sens(y, p, alvo=SENS_ALVO):
    """Nível 1. Entre os limiares com sensibilidade >= alvo, o MAIOR (o que mais poupa especificidade).
    Interpretação do 'menor limiar com sensibilidade >= 0,85' do CLAUDE.md: o limiar mais baixo daria sensibilidade 1
    e especificidade 0; o que se quer é o ponto mais alto da curva que ainda cumpre o alvo. Regra: p >= limiar => positivo."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    i = int(np.argmax(tpr >= alvo))
    return float(thr[i])


def limiar_youden(y, p):
    """Nível 2: índice de Youden (sensibilidade + especificidade - 1)."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    return float(thr[int(np.argmax(tpr - fpr))])


def limiar_para(nivel, y, p):
    return limiar_sens(y, p) if nivel == 1 else limiar_youden(y, p)


def prob_positiva(P, nivel, colapso=False):
    """Probabilidade da classe positiva. Binário: segunda coluna. Colapso (modelo de 7 classes, seção 10.5):
    nível 1 = P(mel); nível 2 = P(mel) + P(bcc) + P(akiec)."""
    if not colapso:
        return P[:, 1]
    i = {c: j for j, c in enumerate(CLASSES_7)}
    return P[:, i["mel"]] if nivel == 1 else P[:, i["mel"]] + P[:, i["bcc"]] + P[:, i["akiec"]]


def y_colapso(y7, nivel):
    mal = {1: {"mel"}, 2: {"mel", "bcc", "akiec"}}[nivel]
    return np.isin(np.array(CLASSES_7)[y7], list(mal)).astype(int)


# ---------------------------------------------------------------- métricas rápidas (sem sklearn onde dá)
def auc_bin(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_macro_ovr(y, P):
    a = [auc_bin((y == c).astype(int), P[:, c]) for c in range(P.shape[1])]
    return float(np.nanmean(a))


def _conf(y, pred, k):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def calc(y, P, k, thr=None):
    """Métricas de um conjunto (y: rótulos 0..k-1, P: probabilidades n x k). Nos binários, `thr` é o limiar
    congelado da validação (sensibilidade/especificidade e BACC no limiar); a BACC principal usa argmax (limiar 0,5)."""
    y = np.asarray(y); pred = P.argmax(1)
    C = _conf(y, pred, k)
    sup = C.sum(1)
    pres = sup > 0
    rec = np.where(pres, np.diag(C) / np.maximum(sup, 1), np.nan)
    prec_den = C.sum(0)
    prec = np.where(prec_den > 0, np.diag(C) / np.maximum(prec_den, 1), 0.0)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    bacc = float(np.nanmean(rec))
    d = dict(bacc=bacc, bacc_ajustada=(bacc - 1 / k) / (1 - 1 / k), f1_macro=float(np.mean(f1[pres])))
    for j in range(k):
        d[f"recall_{j}"] = float(rec[j])
    if k == 2:
        p = P[:, 1]
        d["auc"] = auc_bin(y, p)
        if thr is not None:
            pr = (p >= thr).astype(int)
            tp = ((pr == 1) & (y == 1)).sum(); fn = ((pr == 0) & (y == 1)).sum()
            tn = ((pr == 0) & (y == 0)).sum(); fp = ((pr == 1) & (y == 0)).sum()
            d["sens_limiar"] = tp / max(tp + fn, 1); d["espec_limiar"] = tn / max(tn + fp, 1)
            d["bacc_limiar"] = (d["sens_limiar"] + d["espec_limiar"]) / 2
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, p)
            d["espec_sens85"] = float(1 - fpr[np.argmax(tpr >= SENS_ALVO)])
        else:
            d["espec_sens85"] = np.nan
    else:
        d["auc"] = auc_macro_ovr(y, P)
    return d


# ---------------------------------------------------------------- bootstrap de lesões (seção 10.3)
class Reamostras:
    """Reamostragens de LESÕES do teste, as mesmas para todos os modelos (comparação pareada).
    `imagem[b]`: índices de imagens da reamostra b; `lesao[b]`: índices de lesões (ordem de lesion_id ordenado)."""
    def __init__(self, lesion_ids, B=N_BOOT, seed=SEMENTE_BOOT):
        les = np.asarray(lesion_ids)
        self.lesoes = np.array(sorted(set(les)))
        pos = {l: i for i, l in enumerate(self.lesoes)}
        self.idx_les = np.array([pos[l] for l in les])           # lesão de cada imagem
        self.grupos = [np.where(self.idx_les == i)[0] for i in range(len(self.lesoes))]
        rng = np.random.RandomState(seed)
        self.lesao = [rng.randint(0, len(self.lesoes), len(self.lesoes)) for _ in range(B)]
        self.imagem = [np.concatenate([self.grupos[g] for g in s]) for s in self.lesao]
        self.B = B


def bootstrap(y, P, k, thr, idxs, mascara=None):
    """Distribuição bootstrap de todas as métricas. `idxs`: lista de vetores de índices (por imagem ou por lesão).
    `mascara`: se dado, restringe as linhas (por coleção): só entram os índices dentro da máscara."""
    saida = {}
    for ix in idxs:
        if mascara is not None:
            ix = ix[mascara[ix]]
        if len(ix) == 0:
            continue
        for m, v in calc(y[ix], P[ix], k, thr).items():
            saida.setdefault(m, []).append(v)
    return {m: np.array(v) for m, v in saida.items()}


def ic95(a):
    a = a[~np.isnan(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def mcnemar_exato(ok_a, ok_b):
    """Teste de McNemar exato (binomial) sobre acertos/erros pareados. Devolve (b, c, p)."""
    b = int((ok_a & ~ok_b).sum()); c = int((~ok_a & ok_b).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, float(p)
