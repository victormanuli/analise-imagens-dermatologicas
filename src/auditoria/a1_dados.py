"""Auditoria A1 (leve): metadados, divisão, rótulos. Recalcula tudo a partir dos arquivos.
Uso: python -I src/auditoria/a1_dados.py"""
import hashlib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
R = Path(__file__).resolve().parents[2]
meta = pd.read_csv(R/"data/raw/HAM10000_metadata.csv")
print("sha256 meta:", hashlib.sha256((R/"data/raw/HAM10000_metadata.csv").read_bytes()).hexdigest())
print("linhas", len(meta), "| lesões", meta.lesion_id.nunique())
assert meta.image_id.is_unique and meta.groupby("lesion_id").dx.nunique().max() == 1
ref = {"nv":6705,"mel":1113,"bkl":1099,"bcc":514,"akiec":327,"vasc":142,"df":115}
assert meta.dx.value_counts().to_dict() == ref
imgs = {p.stem for p in (R/"data/raw/images").glob("*.jpg")}
proc = {p.stem for p in (R/"data/processed/images").glob("*.png")}
print("raw", len(imgs), "proc", len(proc), "== meta:", imgs == set(meta.image_id) == proc)
tr, va, te = [pd.read_csv(R/f"data/splits/{n}.csv") for n in ("train","val","test")]
cols = ["image_id","lesion_id","dx","dx_type","dataset","age","sex","localization","fold"]
for n, d in zip(("train","val","test"), (tr,va,te)):
    assert list(d.columns) == cols, (n, list(d.columns))
S = [set(d.lesion_id) for d in (tr,va,te)]
assert not (S[0]&S[1] or S[0]&S[2] or S[1]&S[2]), "lesão em dois conjuntos"
I = [set(d.image_id) for d in (tr,va,te)]
assert not (I[0]&I[1] or I[0]&I[2] or I[1]&I[2]) and len(I[0]|I[1]|I[2]) == len(meta) == len(tr)+len(va)+len(te)
print("tamanhos", len(tr), len(va), len(te), [round(len(d)/len(meta),4) for d in (tr,va,te)])
print("lesões", [len(s) for s in S])
# folds coerentes com conjuntos
assert set(te.fold)=={0,1,2} and set(va.fold)=={3,4,5} and set(tr.fold)==set(range(6,20))
# refaz divisão do zero (seção 6.1) e compara
sg = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
fold = np.empty(len(meta), int)
for k,(_,idx) in enumerate(sg.split(meta, meta.dx, groups=meta.lesion_id)): fold[idx]=k
m2 = meta.assign(fold=fold).set_index("image_id")
al = pd.concat([tr,va,te]).set_index("image_id")
print("divisão reproduzida idêntica:", (m2.fold.loc[al.index]==al.fold).all())
# conteúdo das colunas bate com o CSV original
orig = meta.set_index("image_id").loc[al.index]
for c in ["lesion_id","dx","dx_type","dataset","sex","localization"]:
    assert (orig[c]==al[c]).all(), c
assert ((orig.age==al.age)|(orig.age.isna()&al.age.isna())).all()
print("colunas dos splits batem com o original")
for n,d in zip(("train","val","test"),(tr,va,te)): print(n, d.dx.value_counts().reindex(sorted(ref)).to_dict())
# proporções por classe vs conjunto
print((pd.concat([tr.assign(c="train"),va.assign(c="val"),te.assign(c="test")]).pipe(lambda d: pd.crosstab(d.dx,d.c,normalize="index"))).round(3))
# mapeamentos de rótulos no código
import sys; sys.path.insert(0,str(R))
from src import dados
assert {k for k,v in dados.NIVEL_1.items() if v}=={"mel"}
assert {k for k,v in dados.NIVEL_2.items() if v}=={"mel","bcc","akiec"}
assert dados.CLASSES_7==["akiec","bcc","bkl","df","mel","nv","vasc"] and set(dados.NIVEL_1)==set(dados.NIVEL_2)==set(ref)
print("mapeamentos OK")
# dx_type/dataset por conjunto (distribuição de atalhos entre splits)
allp = pd.concat([tr.assign(s="train"),va.assign(s="val"),te.assign(s="test")], ignore_index=True)
for c in ["dx_type","dataset"]:
    print(pd.crosstab(allp[c], allp.s, normalize="columns").round(3))
# tabelas de atalhos recomputadas
for col in ("dataset","dx_type"):
    ct = pd.crosstab(meta[col], meta.dx); f = pd.read_csv(R/f"results/tabelas/atalho_{col}_x_dx_contagem.csv", index_col=0)
    assert (f[ct.columns].reindex(ct.index)==ct).all().all(), col
print("tabelas de atalho conferem")
