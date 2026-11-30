"""A3: reproduz a amostra fixa da seção 10.7 (semente 42, CNN nível 3 semente mediana) e a semente mediana por BACC de teste."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score as bacc
H = Path.home() / "dermatologia"; P = H / "results/predicoes"
for n in (1, 2, 3):
    b = {}
    for s in (42, 43, 44):
        d = pd.read_csv(P / f"cnn_nivel{n}_seed{s}_test.csv"); b[s] = bacc(d.y_true, d[[c for c in d.columns if c.startswith('prob_')]].values.argmax(1))
    print(n, {k: round(v, 4) for k, v in b.items()}, "mediana:", sorted(b, key=b.get)[1])
d = pd.read_csv(P / "cnn_nivel3_seed42_test.csv")
C = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
rng = np.random.RandomState(42); out = []
for c, nome in enumerate(C):
    for tipo, cond in (("acerto", d.y_pred == c), ("erro", d.y_pred != c)):
        idx = np.where((d.y_true == c) & cond)[0]
        esc = np.sort(rng.choice(idx, min(5, len(idx)), replace=False)) if len(idx) else []
        out += [(nome, tipo, d.image_id.iloc[i]) for i in esc]
a = pd.read_csv(H / "results/tabelas/erros_amostra_fixa.csv")
mine = set(out); theirs = set(zip(a.classe_real, a.tipo, a.image_id))
print("amostra idêntica:", mine == theirs, len(mine), len(theirs))
# a amostra foi tirada só do teste e as classes e tipos têm o n esperado
print(a.groupby(["classe_real", "tipo"]).size().unstack())
t = pd.read_csv(H / "data/splits/test.csv"); print("todos no teste:", a.image_id.isin(t.image_id).all())
# erro: previsto != real e acerto: previsto == real
print("consistência:", ((a.tipo == "acerto") == (a.previsto == a.classe_real)).all())
