"""Pipeline clássico (CLAUDE.md, seção 8): segmentação por Otsu e features feitas à mão.

Tudo é calculado por imagem, na resolução original das imagens tratadas (600x450).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk

# ---------------------------------------------------------------- parâmetros fixos (seção 8.1 / 8.2)
CANAL_SEG = "B"            # canal azul do RGB (Dice maior que o L do Lab em 100 imagens de treino+val; ver PROGRESSO.md)
RAIO_CIRCULO = 0.48        # fração da diagonal; pixels fora do círculo centrado ficam fora da análise
LIMIAR_VINHETA = 20        # pixels com max(R,G,B) <= 20 (borda preta do dermatoscópio) ficam fora
SIGMA_SUAVIZAR = 2         # gaussiana antes do Otsu
RAIO_ABERTURA = 3
RAIO_FECHAMENTO = 7
FRACAO_MAX_MASCARA = 0.90
FRACAO_MIN_MASCARA = 0.01  # máscara < 1% da imagem = fragmento solto (a lesão real foi descartada por tocar a borda); conta como falha
FRACAO_COR_MIN = 0.05      # uma cor da regra ABCD "conta" se ocupa >= 5% da lesão
NIVEIS_GLCM = 32
DISTANCIAS_GLCM = (1, 3, 5)
ANGULOS_GLCM = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
PROPS_GLCM = ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")
LBP_P, LBP_R = 8, 1

# 6 cores de referência da regra ABCD, em RGB (registradas aqui e no notebook); convertidas para Lab
CORES_RGB = {
    "branco": (255, 255, 255),
    "vermelho": (200, 30, 30),
    "marrom_claro": (205, 150, 90),
    "marrom_escuro": (90, 55, 30),
    "cinza_azulado": (100, 120, 140),
    "preto": (10, 10, 10),
}


def _rgb_para_lab(rgb):
    px = np.array([[rgb]], np.float32) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_RGB2Lab)[0, 0]


CORES_LAB = np.stack([_rgb_para_lab(c) for c in CORES_RGB.values()])


# ---------------------------------------------------------------- segmentação
def mascara_valida(bgr):
    """Região analisável: fora da vinheta preta e dentro do círculo de raio 0,48 x diagonal."""
    h, w = bgr.shape[:2]
    valido = bgr.max(axis=2) > LIMIAR_VINHETA
    valido = cv2.morphologyEx(valido.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    yy, xx = np.mgrid[:h, :w]
    raio = RAIO_CIRCULO * np.hypot(h, w)
    circulo = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= raio ** 2
    return valido & circulo


def elipse_central(h, w):
    """Fallback: elipse central com 50% da área da imagem."""
    m = np.zeros((h, w), np.uint8)
    a, b = w * np.sqrt(1 / (2 * np.pi)), h * np.sqrt(1 / (2 * np.pi))
    cv2.ellipse(m, (w // 2, h // 2), (int(round(a)), int(round(b))), 0, 0, 360, 1, -1)
    return m.astype(bool)


def canal_para_segmentar(bgr, canal=CANAL_SEG):
    if canal == "L":
        return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    return bgr[..., 0].astype(np.float32)  # canal azul do RGB (B no BGR)


def segmentar(bgr, canal=CANAL_SEG):
    """Otsu no canal escolhido -> abertura/fechamento -> preenche buracos -> descarta componentes que
    tocam a borda (da imagem ou da região inválida) -> maior componente. Devolve (máscara bool, falhou)."""
    h, w = bgr.shape[:2]
    valido = mascara_valida(bgr)
    if valido.sum() < 1000:
        return elipse_central(h, w), 1
    c = cv2.GaussianBlur(canal_para_segmentar(bgr, canal), (0, 0), SIGMA_SUAVIZAR)
    limiar = threshold_otsu(c[valido])
    m = (c < limiar) & valido                      # lesão é mais escura que a pele
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(RAIO_ABERTURA).astype(np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(RAIO_FECHAMENTO).astype(np.uint8))
    m = ndi.binary_fill_holes(m)
    lab = label(m, connectivity=2)
    invalido = ~valido
    melhor, area_melhor = 0, 0
    for r in regionprops(lab):
        comp = lab == r.label
        borda = comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any()
        borda = borda or (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & invalido).any()
        if not borda and r.area > area_melhor:
            melhor, area_melhor = r.label, r.area
    if melhor == 0:
        return elipse_central(h, w), 1
    mask = lab == melhor
    if mask.mean() > FRACAO_MAX_MASCARA or mask.mean() < FRACAO_MIN_MASCARA:
        return elipse_central(h, w), 1
    return mask, 0


def dice_jaccard(m, ref):
    inter = np.logical_and(m, ref).sum()
    soma = m.sum() + ref.sum()
    uniao = np.logical_or(m, ref).sum()
    return (2 * inter / soma if soma else np.nan), (inter / uniao if uniao else np.nan)


# ---------------------------------------------------------------- features
def assimetria(mask):
    """Alinha a lesão pelos eixos principais (momentos), espelha em cada eixo e devolve
    área(XOR)/área(lesão) para os dois eixos e a média."""
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, np.argmax(vals)]                       # eixo maior (x, y)
    ang = np.degrees(np.arctan2(v[1], v[0]))
    raio = int(np.ceil(np.hypot(xs - cx, ys - cy).max())) + 2
    tam = 2 * raio + 1
    # rotação que leva o eixo maior para a horizontal, com o centroide no centro da tela
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += raio - cx
    M[1, 2] += raio - cy
    rot = cv2.warpAffine(mask.astype(np.uint8), M, (tam, tam), flags=cv2.INTER_NEAREST) > 0
    area = rot.sum()
    a1 = np.logical_xor(rot, rot[:, ::-1]).sum() / area
    a2 = np.logical_xor(rot, rot[::-1, :]).sum() / area
    return a1, a2, (a1 + a2) / 2


def features_forma(mask):
    ys, xs = np.nonzero(mask)
    rp = regionprops(mask.astype(np.uint8))[0]
    area = rp.area
    perim = rp.perimeter
    a1, a2, am = assimetria(mask)
    cont, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cont = max(cont, key=cv2.contourArea)[:, 0, :].astype(float)
    d = np.hypot(cont[:, 0] - rp.centroid[1], cont[:, 1] - rp.centroid[0])
    return {
        "assim_eixo1": a1, "assim_eixo2": a2, "assim_media": am,
        "circularidade": 4 * np.pi * area / perim ** 2 if perim > 0 else np.nan,
        "solidez": rp.solidity,
        "excentricidade": rp.eccentricity,
        "irreg_borda": d.std() / d.mean() if d.mean() > 0 else np.nan,
        "area_px": float(area),
        "diametro_eq_px": rp.equivalent_diameter_area,
    }


def features_cor(bgr, mask):
    f32 = bgr.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(f32, cv2.COLOR_BGR2HSV)[mask]       # H 0-360, S e V 0-1
    lab = cv2.cvtColor(f32, cv2.COLOR_BGR2Lab)[mask]       # L 0-100, a e b em escala Lab
    out = {}
    for nome, arr in (("hsv", hsv), ("lab", lab)):
        for i, ch in enumerate(nome):
            v = arr[:, i]
            out[f"{nome}_{ch}_media"] = v.mean()
            out[f"{nome}_{ch}_dp"] = v.std()
            out[f"{nome}_{ch}_skew"] = skew(v) if v.std() > 1e-8 else 0.0
    # número de cores da regra ABCD: vizinho mais próximo em Lab; conta as com >= 5% da lesão
    dist = ((lab[:, None, :] - CORES_LAB[None]) ** 2).sum(-1)
    frac = np.bincount(dist.argmin(1), minlength=len(CORES_LAB)) / len(lab)
    out["n_cores"] = int((frac >= FRACAO_COR_MIN).sum())
    return out


def features_textura(bgr, mask):
    cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = (cinza[y0:y1, x0:x1].astype(np.int32) * NIVEIS_GLCM // 256).astype(np.uint8)
    out = {}
    if crop.shape[0] >= 8 and crop.shape[1] >= 8:
        glcm = graycomatrix(crop, DISTANCIAS_GLCM, ANGULOS_GLCM, levels=NIVEIS_GLCM, symmetric=True, normed=True)
        for p in PROPS_GLCM:
            val = graycoprops(glcm, p)                      # (distâncias, ângulos)
            for i, dist in enumerate(DISTANCIAS_GLCM):
                out[f"glcm_{p}_d{dist}"] = val[i].mean()    # média sobre os ângulos
    else:
        for p in PROPS_GLCM:
            for dist in DISTANCIAS_GLCM:
                out[f"glcm_{p}_d{dist}"] = np.nan
    lbp = local_binary_pattern(cinza, LBP_P, LBP_R, method="uniform")[mask]
    h = np.bincount(lbp.astype(int), minlength=LBP_P + 2)[: LBP_P + 2].astype(float)
    h /= max(h.sum(), 1)
    for i, v in enumerate(h):
        out[f"lbp_{i}"] = v
    return out


def extrair_features(bgr, canal=CANAL_SEG):
    """Segmenta e extrai todas as features de uma imagem. Devolve (dict de features, máscara)."""
    mask, falhou = segmentar(bgr, canal)
    f = {}
    f.update(features_forma(mask))
    f.update(features_cor(bgr, mask))
    f.update(features_textura(bgr, mask))
    f["seg_falhou"] = falhou
    return f, mask
