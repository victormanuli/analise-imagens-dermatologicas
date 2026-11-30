"""Auditoria A2 (CPU): confere features.csv contra a seção 8.2 e recalcula 100 imagens (sorteio semente 7).
1) determinismo: extrair_features de novo == linha do CSV; 2) implementação independente (skimage.color, regionprops,
máscara salva) de área, solidez, excentricidade, circularidade, médias Lab/HSV e n_cores; 3) estatísticas de falha;
4) poder preditivo de seg_falhou isolado e conteúdo dos modelos salvos. Só treino/val."""
import sys, numpy as np, pandas as pd, cv2, joblib
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from src import classico
from skimage import color
from skimage.measure import regionprops
from sklearn.metrics import roc_auc_score
tr = pd.read_csv(R/"data/splits/train.csv"); va = pd.read_csv(R/"data/splits/val.csv")
f = pd.read_csv(R/"data/features/features.csv")
meta = pd.concat([tr, va]).set_index("image_id")
print("colunas:", len(f.columns), [c for c in f.columns][:12], "...")
esperado = 3 + 4*3*0  # só para lembrar: assim(3) forma(4+2) cor(18+1) glcm(15) lbp(10) seg(1)
feat = [c for c in f.columns if c not in ("image_id", "dice_otsu", "jaccard_otsu")]
print("n features:", len(feat))
grupos = {"assim": 3, "forma(circ,solid,exc,irreg)": 4, "tamanho": 2, "hsv/lab": 18, "n_cores": 1,
          "glcm": sum(c.startswith("glcm") for c in feat), "lbp": sum(c.startswith("lbp") for c in feat), "seg_falhou": 1}
print({k: v for k, v in grupos.items()}, "total esperado", 3+4+2+18+1+15+10+1)
assert len(feat) == 54
print("NaN no CSV:", int(f[feat].isna().sum().sum()))
g = f.merge(meta[["dx", "lesion_id"]], left_on="image_id", right_index=True)
print("falhas por classe:", g.groupby("dx").seg_falhou.agg(["sum", "count"]).T.to_dict())
print("falha total", g.seg_falhou.mean().round(4), "Dice mediano", g.dice_otsu.median().round(3), "aceitas", g[g.seg_falhou == 0].dice_otsu.median().round(3))
print("máscara 'area_px' < 1% da imagem:", int((g.area_px < 0.01*600*450).sum()), "; >90%:", int((g.area_px > .9*600*450).sum()))
# seg_falhou isolado
for niv, mp in (("1", {"mel": 1}), ("2", {"mel": 1, "bcc": 1, "akiec": 1})):
    v = va.merge(f, on="image_id"); y = v.dx.map(lambda d: mp.get(d, 0))
    print(f"AUC de seg_falhou sozinho (val) nível {niv}:", round(roc_auc_score(y, v.seg_falhou), 3))
# area_px sozinha
for niv, mp in (("1", {"mel": 1}), ("2", {"mel": 1, "bcc": 1, "akiec": 1})):
    v = va.merge(f, on="image_id"); y = v.dx.map(lambda d: mp.get(d, 0))
    print(f"AUC de area_px sozinha (val) nível {niv}:", round(roc_auc_score(y, v.area_px), 3))
# recomputação
ids = np.random.RandomState(7).choice(f.image_id.values, 100, replace=False)
fi = f.set_index("image_id"); maxrel = {}
bad_indep = 0
for iid in ids:
    bgr = cv2.imread(str(R/f"data/processed/images/{iid}.png"))
    nova, mask = classico.extrair_features(bgr)
    for k in feat:
        a, b = nova[k], fi.loc[iid, k]
        if not (np.isnan(a) and np.isnan(b)):
            d = abs(a-b) / (abs(b) + 1e-9); maxrel[k] = max(maxrel.get(k, 0), d)
    salva = cv2.imread(str(R/f"data/processed/masks/{iid}.png"), 0) > 127
    assert (salva == mask).all(), f"máscara salva difere ({iid})"
    # independente
    rp = regionprops(mask.astype(np.uint8))[0]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab = color.rgb2lab(rgb)[mask]; hsv = color.rgb2hsv(rgb)[mask]
    chk = {"area_px": rp.area, "solidez": rp.solidity, "excentricidade": rp.eccentricity,
           "circularidade": 4*np.pi*rp.area/rp.perimeter**2, "lab_l_media": lab[:, 0].mean(), "lab_a_media": lab[:, 1].mean(),
           "hsv_s_media": hsv[:, 1].mean(), "hsv_v_media": hsv[:, 2].mean()}
    for k, v in chk.items():
        if abs(v - fi.loc[iid, k]) / (abs(v)+1e-9) > 0.01: bad_indep += 1; print("  difere >1%:", iid, k, v, fi.loc[iid, k])
    # n_cores independente
    refs = np.array([color.rgb2lab(np.array(c, float)[None, None]/255)[0, 0] for c in classico.CORES_RGB.values()])
    d2 = ((lab[:, None] - refs[None])**2).sum(-1); fr = np.bincount(d2.argmin(1), minlength=6)/len(lab)
    if int((fr >= .05).sum()) != fi.loc[iid, "n_cores"]: print("  n_cores difere", iid, int((fr >= .05).sum()), fi.loc[iid, "n_cores"])
print("100 imagens: maior diferença relativa por feature (CSV vs nova extração):", {k: float(f"{v:.1e}") for k, v in sorted(maxrel.items(), key=lambda x: -x[1])[:5]})
print("diferenças >1% na implementação independente:", bad_indep)
# modelos salvos
for n in (1, 2, 3):
    for m in ("svm", "rf"):
        d = joblib.load(R/f"models/{m}_nivel{n}_seed42.pkl"); p = d["dados"]
        print(m, n, d["meta"]["cfg"], "n cols", len(d["meta"]["cols"]), "passos", [s for s, _ in p.steps], "class_weight", p.named_steps["clf"].class_weight,
              "dice/jaccard nas cols:", any(c in d["meta"]["cols"] for c in ("dice_otsu", "jaccard_otsu")))
