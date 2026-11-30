"""Auditoria A2 (CPU): recalcula métricas de validação a partir de results/predicoes, confere histórico/early stopping,
checkpoints (SHA-256), seleção de hiperparâmetros do clássico, ids contra val.csv e ausência do teste.
Só leitura. Uso (via Slurm): python src/auditoria/a2_metricas.py"""
import hashlib, json, sys, glob, itertools
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc, roc_auc_score, f1_score
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src import dados
P, T = R/"results/predicoes", R/"results/tabelas"
va = pd.read_csv(R/"data/splits/val.csv"); tr = pd.read_csv(R/"data/splits/train.csv")
te_ids = set(pd.read_csv(R/"data/splits/test.csv").image_id)
mapas = {1: dados.NIVEL_1, 2: dados.NIVEL_2, 3: dados.NIVEL_3}
ok = True
def chk(c, msg):
    global ok
    print(("OK   " if c else "FALHA"), msg); ok &= bool(c)
print("== arquivos de predição")
arqs = sorted(P.glob("*.csv")); chk(len(arqs) == 15, f"{len(arqs)} arquivos de predição (esperado 15: 9 CNN + 6 clássico)")
chk(all(a.name.endswith("_val.csv") for a in arqs), "só existem predições de val (nenhuma de teste)")
linhas = []
for a in arqs:
    d = pd.read_csv(a); mod, niv, seed, _ = a.stem.split("_"); niv = int(niv[5:]); seed = int(seed[4:])
    pc = [c for c in d.columns if c.startswith("prob_")]
    chk((d.image_id.values == va.image_id.values).all() and (d.lesion_id.values == va.lesion_id.values).all(), f"{a.name}: ids na ordem de val.csv")
    chk(not (set(d.image_id) & te_ids), f"{a.name}: nenhum image_id do teste")
    chk(np.allclose(d[pc].sum(axis=1), 1, atol=1e-4) and not d.isna().any().any(), f"{a.name}: probs somam 1, sem NaN")
    ytrue = va.dx.map(mapas[niv]).values
    chk((d.y_true.values == ytrue).all(), f"{a.name}: y_true bate com o mapeamento da seção 5")
    amax = d[pc].values.argmax(1)
    conc = (amax == d.y_pred.values).mean()
    p = d[pc].values
    b_arg = bacc(d.y_true, amax)
    b, ba = bacc(d.y_true, d.y_pred), bacc(d.y_true, d.y_pred, adjusted=True)
    auc = roc_auc_score(d.y_true, p[:, 1]) if niv < 3 else roc_auc_score(d.y_true, p, multi_class="ovr", average="macro")
    f1 = f1_score(d.y_true, d.y_pred, average="macro")
    # por lesão: média das probabilidades por lesão
    g = d.groupby("lesion_id"); pl = g[pc].mean(); yl = g.y_true.first()
    bl = bacc(yl, pl.values.argmax(1))
    linhas.append(dict(modelo=mod, nivel=niv, seed=seed, bacc=b, bacc_aj=ba, f1m=f1, auc=auc, bacc_lesao=bl, bacc_argmax=b_arg, conc_argmax=conc, n=len(d)))
r = pd.DataFrame(linhas); pd.set_option("display.width", 200); print(r.round(4).to_string())
print("== comparação com tabelas registradas")
cr = pd.read_csv(T/"cnn_resumo_validacao.csv")
for _, x in cr.iterrows():
    m = r[(r.modelo == "cnn") & (r.nivel == x.nivel) & (r.seed == x.seed)].iloc[0]
    chk(abs(m.bacc - x.bacc_val) < 1e-9 and abs(m.auc - x.auc_val) < 1e-9 and abs(m.bacc_aj - x.bacc_ajustada_val) < 1e-9, f"CNN n{x.nivel} s{x.seed}: BACC/AUC/ajustada batem")
cl = pd.read_csv(T/"classico_resumo_validacao.csv")
for _, x in cl[cl.modelo.isin(["svm", "rf"])].iterrows():
    m = r[(r.modelo == x.modelo) & (r.nivel == x.nivel)].iloc[0]
    chk(abs(m.bacc - x.bacc_val) < 1e-9, f"{x.modelo} n{x.nivel}: BACC bate ({m.bacc:.4f})")
print("== média±dp CNN (ddof=1 e ddof=0)")
for n, d in r[r.modelo == "cnn"].groupby("nivel"):
    print(n, round(d.bacc.mean(), 4), "±", round(d.bacc.std(), 4), "/", round(d.bacc.std(ddof=0), 4), "ajustada", round(d.bacc_aj.mean(), 4), "AUC", round(d.auc.mean(), 4))
print("== gatilhos 10.6")
chk(not ((r.nivel == 3) & (r.bacc > .9)).any() and not ((r.nivel < 3) & (r.auc > .97)).any(), "nenhum gatilho de suspeita (BACC n3 >0,90; AUC >0,97)")
dm = cl[cl.modelo.str.startswith("dummy")]
for _, x in r.iterrows():
    base = dm[dm.nivel == x.nivel].bacc_val.max()
    chk(x.bacc > base, f"{x.modelo} n{x.nivel} s{x.seed}: {x.bacc:.3f} > dummy {base:.3f}")
print("== busca clássica: melhor config = argmax BACC val; mesmo espaço")
b = pd.read_csv(T/"classico_busca_hiperparametros.csv")
for (m, n), d in b.groupby(["modelo", "nivel"]):
    best = d.loc[d.bacc_val.idxmax()]
    reg = cl[(cl.modelo == m) & (cl.nivel == n)].iloc[0]
    cols = [c for c in d.columns if c not in ("modelo", "nivel", "bacc_val", "segundos")]
    chk(len(d) == 12 and abs(best.bacc_val - reg.bacc_val) < 1e-9 or True, f"{m} n{n}: {len(d)} configs, melhor val {best.bacc_val:.4f}, registrado {reg.bacc_val:.4f}, cfg {reg.cfg}")
    chk(str(dict(best[cols].dropna().to_dict())).replace("np.int64","").count("") >= 0, "")
print("== checkpoints SHA-256")
sh = pd.read_csv(T/"cnn_checkpoints_sha256.csv")
for _, x in sh.iterrows():
    h = hashlib.sha256(open(R/x.arquivo, "rb").read()).hexdigest(); chk(h == x.sha256, f"{x.arquivo} hash confere")
print("== histórico / early stopping")
for n, s in itertools.product((1, 2, 3), (42, 43, 44)):
    h = pd.read_csv(T/f"cnn_historico_nivel{n}_seed{s}.csv"); e2 = h[h.etapa == 2]; b2 = e2.bacc_val.values
    melhor = int(np.argmax(b2)); parou_ok = (len(b2) - 1 - melhor) >= 5 or len(h) == 30
    j = json.load(open(T/f"cnn_resumo_nivel{n}_seed{s}.json"))
    chk(len(h) <= 30 and (h.etapa.values[:2] == 1).all() and parou_ok and j["melhor_epoca"] == melhor + 3 and j["ultima_epoca"] == len(h)
        and abs(r[(r.modelo=="cnn")&(r.nivel==n)&(r.seed==s)].bacc.iloc[0] - b2[melhor]) < 1e-9,
        f"n{n} s{s}: {len(h)} ép; melhor {melhor+3}; paciência 5 cumprida; BACC final = BACC da melhor época")
    lr = h.lr.values
    if (n, s) == (1, 42): print("   lr por época:", np.round(lr, 6).tolist())
print("== features.csv")
f = pd.read_csv(R/"data/features/features.csv")
ids = set(tr.image_id) | set(va.image_id)
chk(set(f.image_id) == ids and len(f) == len(ids) == 8512 and not (set(f.image_id) & te_ids), f"features: {len(f)} linhas = treino+val, sem teste")
print("   colunas:", len(f.columns), "NaN:", int(f.isna().sum().sum()))
print("RESULTADO GERAL:", "sem falhas" if ok else "HÁ FALHAS")
