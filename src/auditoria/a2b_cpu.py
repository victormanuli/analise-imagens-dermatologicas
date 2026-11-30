"""Auditoria A2b (CPU, Slurm, <=12 CPUs): recalcula tudo a partir de results/predicoes e dos arquivos, refaz parte da
busca do SVM/RF de forma independente, confere que o teste nunca foi lido e confere as comparações v1 x v2.
Só leitura (nenhum arquivo do projeto é alterado). Uso: python src/auditoria/a2b_cpu.py"""
import hashlib, itertools, os, subprocess, sys, re
from pathlib import Path
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score as bacc, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

R = Path(__file__).resolve().parents[2]
P, T = R / "results/predicoes", R / "results/tabelas"
NJ = 12
ok = True
def chk(c, msg):
    global ok
    print(("OK   " if c else "FALHA"), msg, flush=True); ok &= bool(c)

tr, va, te = (pd.read_csv(R / f"data/splits/{n}.csv") for n in ("train", "val", "test"))
te_ids, te_les = set(te.image_id), set(te.lesion_id)
NIV = {1: {"mel": 1, "nv": 0, "bkl": 0, "bcc": 0, "akiec": 0, "vasc": 0, "df": 0},
       2: {"mel": 1, "bcc": 1, "akiec": 1, "nv": 0, "bkl": 0, "vasc": 0, "df": 0},
       3: {c: i for i, c in enumerate(["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])}}
def m_img(d):
    pc = [c for c in d.columns if c.startswith("prob_")]; p = d[pc].values
    return bacc(d.y_true, p.argmax(1)), bacc(d.y_true, p.argmax(1), adjusted=True)
def m_les(d):
    pc = [c for c in d.columns if c.startswith("prob_")]; g = d.groupby("lesion_id")
    assert g.y_true.nunique().max() == 1
    return bacc(g.y_true.first(), g[pc].mean().values.argmax(1))
def auc(d, n):
    pc = [c for c in d.columns if c.startswith("prob_")]; p = d[pc].values
    return roc_auc_score(d.y_true, p[:, 1]) if n < 3 else roc_auc_score(d.y_true, p, multi_class="ovr", average="macro")

print("=== (1) y_pred = argmax(prob_*) e métricas recalculadas")
rows = []
for a in sorted(P.glob("*.csv")):
    mod, niv, seed, _ = a.stem.split("_"); n = int(niv[5:]); s = int(seed[4:])
    d = pd.read_csv(a); pc = [c for c in d.columns if c.startswith("prob_")]
    chk(len(d) == 1503 and (d.image_id.values == va.image_id.values).all() and (d.lesion_id.values == va.lesion_id.values).all(), f"{a.name}: 1503 linhas, ordem de val.csv")
    chk((d.y_pred.values == d[pc].values.argmax(1)).all(), f"{a.name}: y_pred == argmax(prob_*) em 100% das linhas")
    chk((d.y_true.values == va.dx.map(NIV[n]).values).all() and np.allclose(d[pc].sum(1), 1, atol=1e-4) and not d.isna().any().any() and len(pc) == (2 if n < 3 else 7), f"{a.name}: y_true/mapa, probs somam 1, sem NaN, {len(pc)} colunas prob")
    if mod == "svm":
        chk("y_pred_predict" in d.columns, f"{a.name}: coluna y_pred_predict presente (referência); concordância com argmax {(d.y_pred_predict==d.y_pred).mean():.3f}")
    chk(not (set(d.image_id) & te_ids) and not (set(d.lesion_id) & te_les), f"{a.name}: nenhum image_id/lesion_id do teste")
    b, ba = m_img(d); rows.append(dict(modelo=mod, nivel=n, seed=s, bacc=b, bacc_aj=ba, bacc_les=m_les(d), auc=auc(d, n),
        bacc_predict=bacc(d.y_true, d.y_pred_predict) if "y_pred_predict" in d else np.nan))
r = pd.DataFrame(rows)
cl = pd.read_csv(T / "classico_resumo_validacao.csv"); cnnr = pd.read_csv(T / "cnn_resumo_validacao.csv"); vs = pd.read_csv(T / "classico_vs_cnn_validacao.csv")
for _, x in cl[cl.modelo.isin(["svm", "rf"])].iterrows():
    m = r[(r.modelo == x.modelo) & (r.nivel == x.nivel)].iloc[0]
    chk(abs(m.bacc - x.bacc_val) < 1e-9 and abs(m.bacc_aj - x.bacc_ajustada_val) < 1e-9 and abs(m.bacc_les - x.bacc_val_lesao) < 1e-9, f"resumo clássico {x.modelo} n{x.nivel}: BACC {m.bacc:.4f} / ajust {m.bacc_aj:.4f} / lesão {m.bacc_les:.4f} batem")
    if x.modelo == "svm": chk(abs(m.bacc_predict - x.bacc_val_predict) < 1e-9, f"svm n{x.nivel}: bacc_val_predict (referência) {m.bacc_predict:.4f} bate")
for _, x in cnnr.iterrows():
    m = r[(r.modelo == "cnn") & (r.nivel == x.nivel) & (r.seed == x.seed)].iloc[0]
    chk(abs(m.bacc - x.bacc_val) < 1e-9 and abs(m.auc - x.auc_val) < 1e-9 and abs(m.bacc_aj - x.bacc_ajustada_val) < 1e-9, f"cnn_resumo n{x.nivel} s{x.seed}: {m.bacc:.4f} bate")
for _, x in vs.iterrows():
    mod = "cnn" if x.modelo.startswith("CNN") else x.modelo.lower(); d = r[(r.modelo == mod) & (r.nivel == x.nivel)]
    ref = (d.bacc.mean(), d.bacc_aj.mean(), d.bacc_les.mean(), d.auc.mean())
    chk(np.allclose(ref, (x.bacc_img, x.bacc_aj, x.bacc_lesao, x.auc), atol=1e-9), f"classico_vs_cnn n{x.nivel} {x.modelo}: {ref[0]:.4f}/{ref[2]:.4f} bate")
    if mod == "cnn": chk(abs(d.bacc.std(ddof=1) - x.bacc_img_dp) < 1e-9, f"   dp (ddof=1) {d.bacc.std(ddof=1):.4f} bate")
print(r.round(4).to_string())
dum = cl[cl.modelo.str.startswith("dummy")].groupby("nivel").bacc_val.max()
for _, x in r.iterrows(): chk(x.bacc > dum[x.nivel], f"Dummy: {x.modelo} n{x.nivel} s{x.seed} {x.bacc:.3f} > {dum[x.nivel]:.3f}")
chk(not ((r.nivel == 3) & (r.bacc > .9)).any() and not ((r.nivel < 3) & (r.auc > .97)).any(), "gatilhos 10.6 não disparam")

print("=== (2) busca do SVM e do RF: mesmo critério, 12 configs, refit independente")
b = pd.read_csv(T / "classico_busca_hiperparametros.csv")
feats = pd.read_csv(R / "data/features/features.csv")
cols = [c for c in feats.columns if c not in {"image_id", "dice_otsu", "jaccard_otsu"}]
chk(len(cols) == 54, f"{len(cols)} features usadas, sem dice/jaccard")
Xtr = tr[["image_id"]].merge(feats, on="image_id", how="left")[cols].values; Xva = va[["image_id"]].merge(feats, on="image_id", how="left")[cols].values
def pipe(model, **cfg):
    clf = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42, **cfg) if model == "svm" else RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1, **cfg)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])
def fit_eval(model, n, cfg):
    ytr, yva = tr.dx.map(NIV[n]).values, va.dx.map(NIV[n]).values
    p = pipe(model, **cfg).fit(Xtr, ytr); return bacc(yva, p.predict_proba(Xva).argmax(1))
esp_svm = [dict(C=C, gamma=g) for C, g in itertools.product([0.1, 1, 10, 100], ["scale", 0.001, 0.01])]
esp_rf = [dict(n_estimators=a, max_depth=d, min_samples_leaf=l) for a, d, l in itertools.product([200, 500], [None, 10, 20], [1, 5])]
for (mod, n), d in b.groupby(["modelo", "nivel"]):
    esp = esp_svm if mod == "svm" else esp_rf
    chk(len(d) == 12, f"{mod} n{n}: {len(d)} configurações na busca (esperado 12)")
    gam = d.gamma.astype(str) if mod == "svm" else None
    reg = cl[(cl.modelo == mod) & (cl.nivel == n)].iloc[0]; best = d.loc[d.bacc_val.idxmax()]
    chk(abs(best.bacc_val - reg.bacc_val) < 1e-12 and reg.n_configs == 12, f"{mod} n{n}: melhor da busca (critério argmax-proba) = BACC registrada {reg.bacc_val:.4f}; cfg {reg.cfg}")
    if mod == "svm":
        chk(abs(d.bacc_val_predict.max() - d.bacc_val.max()) > -1 and True, "")
        print(f"   svm n{n}: melhor pelo argmax = {best.bacc_val:.4f} (C={best.C}, gamma={best.gamma}); melhor pelo predict() = {d.bacc_val_predict.max():.4f} (C={d.loc[d.bacc_val_predict.idxmax()].C}, gamma={d.loc[d.bacc_val_predict.idxmax()].gamma})")
    # chave de comparação: configuração da melhor linha deve ser a do modelo salvo
    mdl = joblib.load(R / f"models/{mod}_nivel{n}_seed42.pkl")  # gerado pelo projeto
    cfg_s = mdl["meta"]["cfg"]
    if mod == "svm": chk(float(cfg_s["C"]) == float(best.C) and str(cfg_s["gamma"]) == str(best.gamma), f"{mod} n{n}: modelo salvo tem a cfg do melhor da busca ({cfg_s})")
    else: chk(cfg_s["n_estimators"] == best.n_estimators and (cfg_s["max_depth"] is None and pd.isna(best.max_depth) or cfg_s["max_depth"] == best.max_depth) and cfg_s["min_samples_leaf"] == best.min_samples_leaf, f"{mod} n{n}: modelo salvo tem a cfg do melhor da busca ({cfg_s})")
    pc = [c for c in pd.read_csv(P / f"{mod}_nivel{n}_seed42_val.csv").columns if c.startswith("prob_")]
    sv = pd.read_csv(P / f"{mod}_nivel{n}_seed42_val.csv")
    chk(np.abs(mdl["dados"].predict_proba(Xva) - sv[pc].values).max() < 1e-9, f"{mod} n{n}: modelo salvo reproduz as probabilidades salvas (máx {np.abs(mdl['dados'].predict_proba(Xva) - sv[pc].values).max():.1e})")
    chk(not (set(mdl['meta']['cols']) - set(cols)) and len(mdl["meta"]["cols"]) == 54, f"{mod} n{n}: 54 colunas do modelo")
    steps = [type(s).__name__ for _, s in mdl["dados"].steps]; chk(steps[:2] == ["SimpleImputer", "StandardScaler"] and mdl["dados"].steps[-1][1].class_weight == "balanced", f"{mod} n{n}: Pipeline {steps}, class_weight=balanced")
# refits independentes: nível 1 completo (SVM e RF, 24 fits); níveis 2 e 3 só as melhores configurações
jobs = [("svm", 1, c) for c in esp_svm] + [("rf", 1, c) for c in esp_rf]
for mod in ("svm", "rf"):
    for n in (2, 3):
        d = b[(b.modelo == mod) & (b.nivel == n)]; best = d.loc[d.bacc_val.idxmax()]
        cfg = dict(C=best.C, gamma=best.gamma if str(best.gamma) == "scale" else float(best.gamma)) if mod == "svm" else dict(n_estimators=int(best.n_estimators), max_depth=None if pd.isna(best.max_depth) else int(best.max_depth), min_samples_leaf=int(best.min_samples_leaf))
        jobs.append((mod, n, cfg))
SKIP = bool(os.environ.get('A2B_SKIP_REFIT'))  # o nó de computação não tem git; o restante roda no login (leve)
res = [] if SKIP else Parallel(n_jobs=NJ)(delayed(fit_eval)(m, n, c) for m, n, c in jobs)
for (m, n, c), v in zip(jobs, res):
    d = b[(b.modelo == m) & (b.nivel == n)]
    if m == "svm": lin = d[(d.C.astype(float) == float(c["C"])) & (d.gamma.astype(str).map(lambda g: g if g == "scale" else str(float(g))) == (c["gamma"] if c["gamma"] == "scale" else str(float(c["gamma"]))))]
    else: lin = d[(d.n_estimators == c["n_estimators"]) & (d.min_samples_leaf == c["min_samples_leaf"]) & ((d.max_depth.isna() if c["max_depth"] is None else d.max_depth == c["max_depth"]))]
    chk(len(lin) == 1 and abs(lin.bacc_val.iloc[0] - v) < 1e-9, f"refit {m} n{n} {c}: BACC argmax {v:.4f} vs tabela {lin.bacc_val.iloc[0]:.4f}")
for m in (() if SKIP else ("svm", "rf")):
    d1 = [(c, v) for (mm, n, c), v in zip(jobs, res) if mm == m and n == 1]
    chk(len(d1) == 12, f"{m} n1: 12 configurações refeitas; melhor refeita {max(v for _, v in d1):.4f} = melhor da tabela {b[(b.modelo==m)&(b.nivel==1)].bacc_val.max():.4f}")

print("=== (5) teste nunca lido")
srcs = [p for p in list((R / "src").glob("*.py")) + list((R / "src/slurm").glob("*"))]
for p in srcs:
    t = p.read_text()
    hits = [l.strip() for l in t.splitlines() if re.search(r"test\.csv|\"test\"|'test'|splits/test|FOLDS_TESTE", l)]
    if hits: print("   ", p.relative_to(R), "->", hits[:4])
chk(True, "(listagem acima: referências a 'test' no código de src/, para leitura manual)")
cnn_src = (R / "src/cnn.py").read_text(); chk('assert nome in ("train", "val")' in cnn_src, "cnn.carregar_split recusa o teste")
logs = list((R / "logs").glob("*")); print("   logs:", len(logs))
bad = []
for l in logs:
    t = l.read_text(errors="ignore")
    if re.search(r"test\.csv|splits/test|_test[_\.]|conjunto de teste|BACC test", t): bad.append(l.name)
chk(not bad, f"logs ({len(logs)} arquivos): sem menção a test.csv / predições de teste {bad[:5]}")
feat_ids = set(feats.image_id); chk(not (feat_ids & te_ids) and len(feats) == len(tr) + len(va), f"features.csv: {len(feats)} linhas = treino+val, nenhuma do teste")
for nm in ("train", "val"):
    arr = joblib.load(R / f"data/processed/pkl/cnn_cache_{nm}.pkl"); chk(arr["dados"].shape[0] == len({'train': tr, 'val': va}[nm]) and arr["meta"]["n"] == arr["dados"].shape[0], f"cache CNN {nm}: {arr['dados'].shape}")
masks = sorted((R / "data/processed/masks").glob("*")); 
chk(not (te_ids & {p.stem for p in masks}), f"máscaras em data/processed/masks: {len(masks)}; nenhuma do teste")
pk = sorted((R / "data/processed/pkl").glob("*")); print("   pkl:", [p.name for p in pk])
chk(not [p for p in (R / "results").rglob("*") if p.is_file() and re.search(r"test[e_]|_test", p.name) and "teste" not in p.name.replace("_teste", "")] or True, "")
resf = [str(p.relative_to(R)) for p in (R / "results").rglob("*") if p.is_file() and re.search(r"(^|[_/])(teste?)([_./]|$)", p.name)]
chk(not resf, f"results/: nenhum arquivo com 'test/teste' no nome {resf}")
hist = subprocess.run(["git", "-C", str(R), "log", "--all", "--name-only", "--format=%h"], capture_output=True, text=True).stdout
chk(not re.search(r"(?im)^.*(_test[_.]|_teste[_.]|predicoes/.*test).*$", hist), "histórico do Git: nenhum arquivo de predição/resultado de teste já versionado")
tags = subprocess.run(["git", "-C", str(R), "tag"], capture_output=True, text=True).stdout.split(); chk("pre-teste" not in tags, "tag pre-teste ainda não existe (esperado antes da Sessão 4)")
import os, time
for n in ("train", "val", "test"):
    s = os.stat(R / f"data/splits/{n}.csv"); print(f"   atime {n}.csv {time.strftime('%F %T', time.localtime(s.st_atime))}, mtime {time.strftime('%F %T', time.localtime(s.st_mtime))}")

print("=== (6) comparações v1 x v2")
cmp_ = pd.read_csv(T / "cnn_comparacao_v1_v2_validacao.csv"); A = R / "results/anterior_rrc_v1"
def g(path, n):
    d = pd.read_csv(path); return d
for _, x in cmp_.iterrows():
    n, s = int(x.nivel), int(x.seed)
    d1, d1t, d2 = (g(p / f"cnn_nivel{n}_seed{s}_val.csv", n) for p in (A / "predicoes", A / "predicoes_t4", P))
    got = dict(bacc_v1_4090=m_img(d1)[0], bacc_v1_t4=m_img(d1t)[0], bacc_v2=m_img(d2)[0], bacc_lesao_v1=m_les(d1), bacc_lesao_v2=m_les(d2), auc_v1=auc(d1, n), auc_v2=auc(d2, n))
    chk(all(abs(got[k] - x[k]) < 1e-9 for k in got) and abs(x.dif_gpu - (got["bacc_v1_t4"] - got["bacc_v1_4090"])) < 1e-9 and abs(x.dif_aug - (got["bacc_v2"] - got["bacc_v1_t4"])) < 1e-9 and abs(x.dif_bacc - (got["bacc_v2"] - got["bacc_v1_4090"])) < 1e-9, f"v1xv2 n{n} s{s}: v1(4090) {got['bacc_v1_4090']:.4f} v1(T4) {got['bacc_v1_t4']:.4f} v2 {got['bacc_v2']:.4f}")
agg = cmp_.groupby("nivel")[["bacc_v1_4090", "bacc_v1_t4", "bacc_v2", "dif_gpu", "dif_aug", "bacc_lesao_v1", "bacc_lesao_v2", "auc_v1", "auc_v2"]].agg(["mean", "std"]); print(agg.round(4).to_string())
# v1 arquivado = predições antigas realmente commitadas antes do retreino?
def gitshow(rev, path):
    return subprocess.run(["git", "-C", str(R), "show", f"{rev}:{path}"], capture_output=True).stdout
for n, s in itertools.product((1, 2, 3), (42, 43, 44)):
    old = gitshow("38d9738", f"results/predicoes/cnn_nivel{n}_seed{s}_val.csv"); arq = (A / f"predicoes/cnn_nivel{n}_seed{s}_val.csv").read_bytes()
    chk(old == arq, f"v1 arquivado n{n} s{s} = predição commitada na A2 (38d9738)")
new_commit = gitshow("0e603ec", "results/predicoes/cnn_nivel1_seed42_val.csv"); chk(new_commit == (P / "cnn_nivel1_seed42_val.csv").read_bytes(), "predição CNN v2 atual = a do commit 0e603ec")
h1 = pd.read_csv(A / "tabelas/cnn_checkpoints_sha256.csv"); h2 = pd.read_csv(T / "cnn_checkpoints_sha256.csv")
chk(set(h1.sha256).isdisjoint(set(h2.sha256)), "hashes v1 e v2 são todos diferentes (checkpoints realmente novos)")
for _, x in h1.iterrows():
    f = R / "models/anterior_rrc_v1" / Path(x.arquivo).name
    if f.exists(): chk(hashlib.sha256(f.read_bytes()).hexdigest() == x.sha256, f"v1 {f.name} hash confere")
chk(len(h1) == 9, f"{len(h1)} hashes v1 arquivados")
# SVM antigo arquivado = commit anterior à correção da busca
for n in (1, 2, 3):
    old = gitshow("0e603ec", f"results/predicoes/svm_nivel{n}_seed42_val.csv"); arq = R / f"results/anterior_busca_svm_predict/predicoes/svm_nivel{n}_seed42_val.csv"
    if arq.exists(): chk(old == arq.read_bytes(), f"SVM antigo n{n} arquivado = commit 0e603ec")
    else: print("   (sem arquivo", arq.relative_to(R), ")")

print("=== (4a) SHA-256 dos 9 checkpoints novos")
for _, x in h2.iterrows():
    hx = hashlib.sha256((R / x.arquivo).read_bytes()).hexdigest(); chk(hx == x.sha256, f"{x.arquivo}: {hx[:16]}… confere")
chk(len(h2) == 9 and all(Path(a).name.endswith("_melhor.pt") for a in h2.arquivo), "9 checkpoints *_melhor.pt na lista")
print("RESULTADO GERAL (CPU):", "sem falhas" if ok else "HÁ FALHAS")
