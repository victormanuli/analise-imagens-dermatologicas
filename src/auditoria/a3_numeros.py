"""A3: confere números do relatório/notebook contra results/. Heurística: todo número decimal (vírgula) do texto precisa
existir, arredondado, em algum CSV/JSON de results/ ou ser diferença/produto simples de dois valores de uma mesma tabela."""
import re, json, itertools, numpy as np, pandas as pd
from pathlib import Path
H = Path.home() / "dermatologia"
vals = set()
def add(x):
    try: x = float(x)
    except: return
    if np.isfinite(x):
        for nd in (1, 2, 3):
            vals.add(round(x, nd)); vals.add(round(x * 100, nd)); 
for f in list((H/"results").rglob("*.csv")):
    if "anterior" in str(f) or "predicoes" in str(f): continue
    d = pd.read_csv(f)
    for c in d.columns:
        if d[c].dtype.kind in "fi":
            for x in d[c].dropna().values[:5000]: add(x)
for f in (H/"results/tabelas").glob("*.json"):
    def walk(o):
        if isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
        else: add(o)
    walk(json.load(open(f)))
txt = (H/"results/relatorio.md").read_text()
nums = re.findall(r"(?<![\w.])[−-]?\d+,\d+", txt)
miss = []
for n in nums:
    v = abs(float(n.replace("−", "-").replace(",", ".")))
    nd = len(n.split(",")[1])
    if round(v, nd) not in vals and round(v, nd) + 0 not in vals:
        miss.append(n)
print(len(nums), "números decimais; sem correspondência direta:", len(set(miss)))
print(sorted(set(miss)))
