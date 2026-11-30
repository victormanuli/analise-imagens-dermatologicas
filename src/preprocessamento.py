"""Pré-processamento oficial (CLAUDE.md, seção 7). Cada imagem é tratada sozinha, sem estatística
do conjunto, então pode rodar antes da divisão (seção 6.4).

Passos: leitura do JPG original (600x450) -> remoção de pelos (DullRazor) -> Shades of Gray p=6 -> PNG.
A resolução é mantida em 600x450; a CNN redimensiona para 224x224 no carregamento.
"""
import sys
from pathlib import Path
import cv2
import numpy as np

# Parâmetros fixos (registrados na seção 7.1 do CLAUDE.md)
KERNEL_BLACKHAT = (13, 13)      # retângulo; equivale ao 9x9 da Aline em 400x300, escalado para 600x450
LIMIAR_PELO = 20                # binário, sobre o black-hat do canal cinza (10 marcava 9% da imagem na mediana; 20 marca 3,4%)
RAIO_INPAINT = 3                # cv2.INPAINT_TELEA
P_MINKOWSKI = 6                 # Shades of Gray
LIMIAR_VINHETA = 20             # pixels com max(R,G,B) <= 20 (borda escura do dermatoscópio) não entram no iluminante


def remover_pelos(bgr):
    """DullRazor simplificado: black-hat no cinza, limiar, dilatação leve da máscara, inpaint."""
    cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, KERNEL_BLACKHAT)
    bh = cv2.morphologyEx(cinza, cv2.MORPH_BLACKHAT, kernel)
    _, mascara = cv2.threshold(bh, LIMIAR_PELO, 255, cv2.THRESH_BINARY)
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr, mascara, RAIO_INPAINT, cv2.INPAINT_TELEA), mascara


def shades_of_gray(bgr, p=P_MINKOWSKI):
    """Normalização de cor por imagem (Finlayson & Trezzi, 2004).
    Iluminante por canal = norma de Minkowski p dos pixels fora da vinheta; cada canal é dividido
    pelo seu iluminante e reescalado para manter o brilho médio."""
    img = bgr.astype(np.float64)
    valido = img.max(axis=2) > LIMIAR_VINHETA
    if valido.sum() < 100:
        valido = np.ones(valido.shape, bool)
    px = img[valido]
    ilum = np.power(np.mean(np.power(px, p), axis=0), 1.0 / p)   # (B, G, R)
    ilum = ilum / np.linalg.norm(ilum)
    saida = img / (ilum * np.sqrt(3))
    return np.clip(saida, 0, 255).astype(np.uint8)


def processar(bgr):
    sem_pelos, mascara = remover_pelos(bgr)
    return shades_of_gray(sem_pelos), mascara


def processar_arquivo(origem, destino):
    bgr = cv2.imread(str(origem), cv2.IMREAD_COLOR)
    assert bgr is not None, f"falha ao ler {origem}"
    assert bgr.shape[:2] == (450, 600), f"{origem}: {bgr.shape}"
    out, mascara = processar(bgr)
    cv2.imwrite(str(destino), out)  # PNG sem perda
    return float((mascara > 0).mean())  # fração de pixels tratados como pelo (para log)


def _um(args):
    return args[0].stem, processar_arquivo(*args)


if __name__ == "__main__":
    # uso: python -m src.preprocessamento <pasta_origem> <pasta_destino> <n_processos> [limite]
    import csv
    from multiprocessing import Pool
    orig, dest, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    limite = int(sys.argv[4]) if len(sys.argv) > 4 else None
    dest.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(orig.glob("*.jpg"))[:limite]
    tarefas = [(a, dest / f"{a.stem}.png") for a in arquivos]
    with Pool(n) as pool:
        res = pool.map(_um, tarefas, chunksize=32)
    with open(dest.parent / f"{dest.name}_log_pelos.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image_id", "frac_pelo"]); w.writerows(res)
    print(len(res), "imagens processadas")
