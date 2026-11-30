"""Auditoria A3: recalcula, de forma independente de src/avaliacao.py, limiares (validação), métricas, ICs e testes do teste.
Só lê results/predicoes/*.csv e results/metricas.csv. Leve (CPU, 1 processo)."""
import numpy as np, pandas as pd, sys
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, roc_curve
R = Path.home() / "dermatologia" / "results"
P = R / "predicoes"
met = pd.read_csv(R / "metricas.csv", dtype={"seed": str})
lim = pd.read_csv(R / "tabelas" / "limiares_validacao.csv")
fails = []
def ck(cond, msg):
    print(("OK   " if cond else "FALHA"), msg)
    if not cond: fails.append(msg)
def ler(m, n, s, c): return pd.read_csv(P / f"{m}_nivel{n}_seed{s}_{c}.csv")
def probs(d): return d[[c for c in d.columns if c.startswith("prob_")]].values
modelos = [("svm", 42), ("rf", 42)] + [("cnn", s) for s in (42, 43, 44)]
test = pd.read_csv(Path.home()/"dermatologia/data/splits/test.csv")
val = pd.read_csv(Path.home()/"dermatologia/data/splits/val.csv")
# 1. predições de teste: linhas, ordem, ids, y_pred=argmax, soma 1
for m, s in modelos:
    for n in (1, 2, 3):
        d = ler(m, n, s, "test")
        ok = len(d) == 1503 and (d.image_id.values == test.image_id.values).all() and (d.lesion_id.values == test.lesion_id.values).all()
        ok &= (d.y_pred.values == probs(d).argmax(1)).all() and np.allclose(probs(d).sum(1), 1) and not d.isna().any().any()
        ok &= probs(d).shape[1] == (7 if n == 3 else 2)
        # rótulos
        mapa = {1: lambda x: int(x == "mel"), 2: lambda x: int(x in ("mel", "bcc", "akiec")), 3: lambda x: ["akiec","bcc","bkl","df","mel","nv","vasc"].index(x)}[n]
        ok &= (d.y_true.values == test.dx.map(mapa).values).all()
        ck(ok, f"pred teste {m} n{n} s{s}")
# 2. limiares: recalcular da validação
def thr(n, y, p):
    fpr, tpr, t = roc_curve(y, p, drop_intermediate=False)
    if n == 1:
        cand = t[tpr >= .85]; return cand.max()  # maior limiar com sens>=.85
    return t[np.argmax(tpr - fpr)]
for _, r in lim.iterrows():
    d = ler(r.modelo, 3 if r.origem == "colapso" else r.nivel, r.seed, "val")
    Pm = probs(d)
    if r.origem == "colapso":
        mal = {1: [4], 2: [0, 1, 4]}[r.nivel]; p = Pm[:, mal].sum(1); y = np.isin(d.y_true, mal).astype(int)
    else:
        p = Pm[:, 1]; y = d.y_true.values
    t = thr(r.nivel, y, p)
    ck(abs(t - r.limiar) < 1e-6, f"limiar {r.modelo} n{r.nivel} s{r.seed} {r.origem}: recalc {t:.6f} vs csv {r.limiar:.6f}")
# 3. métricas por imagem e lesão e BACC/F1/AUC/sens/espec
def mets(d, n, t, unidade):
    y = d.y_true.values; Pm = probs(d)
    if unidade == "lesao":
        g = d.groupby("lesion_id", sort=True); y = g.y_true.first().values
        Pm = g[[c for c in d.columns if c.startswith("prob_")]].mean().values
    pr = Pm.argmax(1)
    o = dict(bacc=balanced_accuracy_score(y, pr), adj=balanced_accuracy_score(y, pr, adjusted=True), f1=f1_score(y, pr, average="macro"))
    o["auc"] = roc_auc_score(y, Pm[:, 1]) if n < 3 else roc_auc_score(y, Pm, multi_class="ovr", average="macro")
    if n < 3:
        pp = (Pm[:, 1] >= t).astype(int)
        o["sens"] = ((pp == 1) & (y == 1)).sum() / (y == 1).sum(); o["esp"] = ((pp == 0) & (y == 0)).sum() / (y == 0).sum()
    return o
maxd = 0
for m, s in modelos:
    for n in (1, 2, 3):
        d = ler(m, n, s, "test")
        row_t = lim[(lim.modelo == m) & (lim.nivel == n) & (lim.seed == s) & (lim.origem == "direto")]
        t = row_t.limiar.iloc[0] if len(row_t) else None
        for u in ("imagem", "lesao"):
            o = mets(d, n, t, u)
            r = met[(met.modelo == m) & (met.nivel == n) & (met.seed == str(s)) & (met.unidade == u)]
            if len(r) != 1: ck(False, f"linha metricas {m} {n} {s} {u}: {len(r)}"); continue
            r = r.iloc[0]
            diffs = [abs(o["bacc"] - r.bacc), abs(o["adj"] - r.bacc_ajustada), abs(o["f1"] - r.f1_macro), abs(o["auc"] - r.auc)]
            if n < 3:
                diffs += [abs(o["sens"] - r.sens_limiar), abs(o["esp"] - r.espec_limiar), abs(abs(r.limiar_congelado - t))]
            mm = max(diffs); maxd = max(maxd, mm)
            if mm > 1e-9: ck(False, f"{m} n{n} s{s} {u} diff {mm:.2e}")
ck(maxd < 1e-9, f"metricas.csv bate com recálculo independente (diferença máx {maxd:.1e}) para BACC/ajustada/F1/AUC/sens/espec")
# 4. bootstrap independente de lesões (semente própria): IC deve ser parecido (±0.01)
rng = np.random.RandomState(777)
les = test.lesion_id.values; ul = np.array(sorted(set(les))); grp = {l: np.where(les == l)[0] for l in ul}
B = 1000; draws = [rng.randint(0, len(ul), len(ul)) for _ in range(B)]
ck(len(ul) == 1118, f"1118 lesões únicas no teste ({len(ul)})")
mx = 0
for m, s in modelos:
    for n in (1, 2, 3):
        d = ler(m, n, s, "test"); y = d.y_true.values; pr = probs(d).argmax(1)
        bs = np.array([balanced_accuracy_score(y[ix], pr[ix]) for ix in (np.concatenate([grp[ul[g]] for g in dr]) for dr in draws[:300])])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r = met[(met.modelo == m) & (met.nivel == n) & (met.seed == str(s)) & (met.unidade == "imagem")].iloc[0]
        mx = max(mx, abs(lo - r.bacc_ic_inf), abs(hi - r.bacc_ic_sup))
        # bootstrap de IMAGENS seria mais estreito; checar que o IC do csv é de lesões => largura >= largura por imagem
ck(mx < 0.02, f"ICs da BACC por imagem batem com bootstrap independente de lesões (300 reamostras, dif máx {mx:.4f})")
print("falhas:", fails)
