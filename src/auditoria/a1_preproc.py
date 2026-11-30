"""Auditoria A1 (pesada, via Slurm): refaz o pré-processamento em amostra e compara com os PNGs;
confere log de pelos e propriedades das imagens. Uso: python -I src/auditoria/a1_preproc.py <n_amostra> <n_proc>"""
import sys
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src import preprocessamento as P

def um(stem):
    bgr = cv2.imread(str(R/f"data/raw/images/{stem}.jpg"))
    png = cv2.imread(str(R/f"data/processed/images/{stem}.png"))
    out, m = P.processar(bgr)
    # variante errada de controle: sem remoção de pelos (para provar que a comparação discrimina)
    ctrl = P.shades_of_gray(bgr)
    return stem, bgr.shape, png.shape, int(np.abs(out.astype(int)-png.astype(int)).max()), \
        float(np.abs(ctrl.astype(int)-png.astype(int)).mean()), float((m>0).mean()), float(png.mean())

def ler(stem):
    im = cv2.imread(str(R/f"data/processed/images/{stem}.png"), cv2.IMREAD_UNCHANGED)
    if im is None: return stem, None, None, None
    return stem, im.shape, float(im.mean()), int(im.max())

if __name__ == "__main__":
    n, nproc = int(sys.argv[1]), int(sys.argv[2])
    assert nproc <= 16
    log = pd.read_csv(R/"data/processed/images_log_pelos.csv")
    print("log: n=%d ids únicos=%s mediana=%.4f média=%.4f p95=%.4f max=%.4f >50%%: %d" % (
        len(log), log.image_id.is_unique, log.frac_pelo.median(), log.frac_pelo.mean(), log.frac_pelo.quantile(.95), log.frac_pelo.max(), (log.frac_pelo>.5).sum()))
    # mediana com limiar 20: CLAUDE.md 7.1 diz 1,4%; PROGRESSO diz 3,4%
    rng = np.random.default_rng(1)
    amostra = list(rng.choice(log.image_id.values, n, replace=False))
    with Pool(nproc) as pool: res = pool.map(um, amostra, chunksize=4)
    d = pd.DataFrame(res, columns=["id","shape_raw","shape_png","maxdiff","dif_ctrl_sem_pelos","frac","brilho"])
    print("shapes raw:", d.shape_raw.astype(str).unique(), "png:", d.shape_png.astype(str).unique())
    print("max |diff| pixel refeito vs PNG: max=%d (0 = idêntico)" % d.maxdiff.max())
    print("diferença média do controle sem pelos vs PNG: mediana %.3f" % d.dif_ctrl_sem_pelos.median())
    lg = log.set_index("image_id").frac_pelo
    print("frac recalculada == log (tol 1e-9):", np.allclose(d.frac.values, lg.loc[d.id].values, atol=1e-9))
    with Pool(nproc) as pool: chk = pool.map(ler, list(log.image_id), chunksize=32)
    bad = [c[0] for c in chk if c[1] != (450, 600, 3)]
    br = np.array([c[2] for c in chk if c[2] is not None])
    print("PNGs lidos: %d; fora de 450x600x3 ou ilegíveis: %d %s" % (len(chk), len(bad), bad[:5]))
    print("brilho médio: min %.1f mediana %.1f max %.1f; imagens com média<20: %d" % (br.min(), np.median(br), br.max(), (br<20).sum()))
