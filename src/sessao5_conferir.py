"""Sessão 5: conferência de fatos. Todo número decimal dos textos precisa existir em results/.

Monta um conjunto com todos os valores numéricos de results/metricas.csv e results/tabelas/*.csv
(a 1, 2 e 3 casas, em fração e em %) e lista os números do texto que não aparecem nele.
Também varre os textos atrás de marcas de estilo (travessões, contrastes, negrito).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.sessao5_textos import B  # noqa: E402

pool = set()
arqs = [RAIZ / "results" / "metricas.csv"] + sorted((RAIZ / "results" / "tabelas").glob("*.csv"))
for a in arqs:
    try:
        d = pd.read_csv(a, header=None, low_memory=False)
    except Exception:
        continue
    for v in pd.to_numeric(d.stack(), errors="coerce").dropna().values:
        for x in (v, abs(v)):
            for n in (1, 2, 3):
                pool.add(f"{x:.{n}f}")
                pool.add(f"{x * 100:.{n}f}")
    # textos como "0.724 [0.676; 0.768]" (colunas já formatadas) e "{'C': 10, ...}"
    for s in d.stack().map(str):
        for t in re.findall(r"-?\d+\.\d+", s):
            pool.add(t.lstrip("-"))
# valores citados no CLAUDE.md/PROGRESSO.md e derivados de contagens (conferidos à mão)
extras = {"0,881", "0,830", "0,5", "0,85", "0,90", "0,97", "0,7", "1,0", "0,05", "1,09", "1,5", "0,143", "0,00", "0,04", "0,06",
          "3,4", "55", "0,50", "0,01", "0,3"}
pool |= {e.replace(",", ".") for e in extras}

texto = "\n".join(it[1] for b in B.values() for it in b if it[0] == "md")
texto += "\n".join(it[2] for b in B.values() for it in b if it[0] == "tab")
nums = re.findall(r"(?<![\w.])\d+,\d+(?![\w])", texto)
faltam = sorted({n for n in nums if n.replace(",", ".") not in pool}, key=lambda s: float(s.replace(",", ".")))
print(f"{len(set(nums))} números decimais distintos no texto; {len(faltam)} sem correspondência automática:")
print(faltam)
print()
for nome, rx in [("travessão", r"[—–]"), ("negrito", r"\*\*"), ("não...mas", r"\bnão\b[^.]{0,60}\bmas\b"), ("não é X, é Y", r"não (é|são|foi|foram)[^.]{0,50}, (é|são|foi|foram)\b"),
                 ("A rather than B", r"\bem vez de\b|\bao invés de\b|\bem lugar de\b")]:
    ach = [m.group(0) for m in re.finditer(rx, texto, flags=re.I)]
    print(nome, len(ach), ach[:8])

# ---- conferência estrita dos intervalos: cada "v [lo; hi]" do texto precisa ser um trio v, lo, hi de results/
trios = []
m = pd.read_csv(RAIZ / "results" / "metricas.csv")
for c in m.columns:
    if c.endswith("_ic_inf"):
        b = c[:-7]
        for _, r in m[[b, c, b + "_ic_sup"]].dropna().iterrows():
            trios.append(tuple(r.values))
for nome, (v, lo, hi) in {"comparacoes_pareadas": ("diferenca", "ic_inf", "ic_sup"), "colapso": ("diferenca_colapso_menos_direto", "ic_inf", "ic_sup")}.items():
    d = pd.read_csv(RAIZ / "results" / "tabelas" / f"{nome}.csv")
    trios += [tuple(r.values) for _, r in d[[v, lo, hi]].dropna().iterrows()]
d = pd.read_csv(RAIZ / "results" / "tabelas" / "por_colecao.csv")
for c in d.columns:
    if c.endswith("_ic_inf"):
        b = c[:-7]
        trios += [tuple(r.values) for _, r in d[[b, c, b + "_ic_sup"]].dropna().iterrows()]
rx = re.compile(r"([+−-]?\d+,\d+) \[([+−-]?\d+,\d+); ([+−-]?\d+,\d+)\]")
ruins = []
tot = 0
for mm in rx.finditer(texto):
    vals = [float(x.replace(",", ".").replace("−", "-")) for x in mm.groups()]
    casas = len(mm.group(1).split(",")[1])
    tot += 1
    if not any(all(abs(round(t[i], casas) - vals[i]) < 1e-9 for i in range(3)) for t in trios):
        ruins.append(mm.group(0))
print(f"\nIntervalos no texto: {tot}; sem trio correspondente em results/: {len(ruins)}")
print(ruins)

# ---- proteção de termos técnicos (seção 15): cada termo precisa continuar no texto
termos = ["sensibilidade", "especificidade", "recall", "balanced accuracy", "F1", "AUC", "intervalo de confiança", "vazamento de dados",
          "validação", "teste", "fine-tuning", "augmentation", "bootstrap", "McNemar", "early stopping", "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
tx = texto.lower() + "\n".join(it[1] for b in B.values() for it in b if it[0] == "md").lower()
print("\nTermos ausentes:", [t for t in termos if t.lower() not in tx])
