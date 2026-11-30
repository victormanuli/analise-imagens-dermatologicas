"""Pipeline CNN (seção 9): EfficientNet-B0 (timm) em duas etapas, Adam, early stopping por BACC na validação.

Só lê train.csv e val.csv. O teste não é aberto aqui (seção 16).
"""
import datetime
import json
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config, dados

NIVEIS = {
    1: (dados.NIVEL_1, ["resto", "melanoma"]),
    2: (dados.NIVEL_2, ["benigno", "maligno"]),
    3: (dados.NIVEL_3, dados.CLASSES_7),
}
ARQUITETURA = "efficientnet_b0"
PESOS = "efficientnet_b0.ra_in1k"
LADO = 224
MEDIA, DP = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

AUG_VERSAO = "v2_centercrop_antes_do_rrc"   # entra no meta do checkpoint: checkpoint de outra augmentation não é retomado
HP = dict(batch=32, epocas_max=30, epocas_cabeca=2, lr_cabeca=1e-3, lr_rede=1e-4, warmup=1, paciencia=5,
          weight_decay=0.0)

# Decisão pós-A2: drop_last=False. Todas as imagens entram em toda época, e o número de passos por época (220 =
# ceil(7009/32)) coincide com o que o scheduler assume. Último batch de cada época: 7009 = 219*32 + 1 imagem.
DROP_LAST = False

PKL = config.DATA / "processed" / "pkl"
MODELOS = config.RAIZ / "models"
PRED = config.RESULTADOS / "predicoes"
TAB = config.RESULTADOS / "tabelas"
IMAGENS = config.DATA / "processed" / "images"


# ---------------------------------------------------------------- dados
def carregar_split(nome, n=None):
    assert nome in ("train", "val"), "teste só é lido na Sessão 4"
    df = pd.read_csv(config.DATA / "splits" / f"{nome}.csv")
    # amostra aleatória (os CSVs vêm ordenados por classe); semente fixa para reproduzir o cache
    return df.sample(n, random_state=0).reset_index(drop=True) if n else df


def cache_imagens(nome, df, n=None):
    """Imagens reduzidas (lado menor = 224, proporção 4:3 mantida, 224x299) em um array uint8.

    É cache de trabalho (seção 14.1); os PNGs de data/processed/images continuam sendo a fonte.
    O corte quadrado de 224x224 é feito no carregamento (centro na avaliação, aleatório no treino).
    """
    arq = PKL / f"cnn_cache_{nome}{'_n' + str(n) if n else ''}.pkl"
    meta = {"ids_hash": dados.sha256(config.DATA / "splits" / f"{nome}.csv")[:16],
            "n": len(df), "lado": LADO, "ids": list(df.image_id[:3])}
    if arq.exists():
        d = joblib.load(arq)
        if d["meta"] == meta:
            return d["dados"]
    h, w = LADO, round(LADO * 600 / 450)
    from concurrent.futures import ThreadPoolExecutor

    def ler(iid):
        im = Image.open(IMAGENS / f"{iid}.png").convert("RGB")
        return np.asarray(im.resize((w, h), Image.LANCZOS))

    with ThreadPoolExecutor(config.MAX_CPUS) as ex:
        arr = np.stack(list(ex.map(ler, df.image_id)))
    PKL.mkdir(parents=True, exist_ok=True)
    joblib.dump({"dados": arr, "meta": meta}, arq)
    return arr


def transformacoes(treino):
    if treino:
        return T.Compose([
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomRotation(360),
            # v2 (correção pós-A2): o recorte quadrado 224x224 central vem ANTES do RandomResizedCrop, e a escala
            # 0,7-1,0 vale sobre esse quadrado. Com a escala sobre o 224x299 inteiro, o lado do recorte nunca passava
            # de 224 e 25% dos sorteios caíam no fallback (corte central), ou seja, quase sem zoom.
            # ratio=(1,1): recorte quadrado, sem achatar a lesão. Lado do recorte = 224*sqrt(escala) = 187-224 px.
            T.CenterCrop(LADO),
            T.RandomResizedCrop(LADO, scale=(0.7, 1.0), ratio=(1.0, 1.0)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(), T.Normalize(MEDIA, DP)])
    return T.Compose([T.CenterCrop(LADO), T.ToTensor(), T.Normalize(MEDIA, DP)])


class DS(Dataset):
    def __init__(self, arr, y, treino):
        self.arr, self.y, self.t = arr, y, transformacoes(treino)

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return self.t(Image.fromarray(self.arr[i])), int(self.y[i])


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def fixar_sementes(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pesos_classe(y, k):
    """Peso da classe c = 1/sqrt(n_c), normalizado para média 1 (seção 9.1)."""
    n = np.maximum(np.bincount(y, minlength=k), 1).astype(float)  # max(.,1): só importa em amostras minúsculas de teste
    w = 1 / np.sqrt(n)
    return w / w.mean()


# ---------------------------------------------------------------- modelo
def criar_modelo(k):
    import timm
    return timm.create_model(ARQUITETURA, pretrained=True, num_classes=k)


@torch.no_grad()
def prever(modelo, loader, dev):
    modelo.eval()
    ps = []
    for x, _ in loader:
        ps.append(torch.softmax(modelo(x.to(dev, non_blocking=True)), 1).cpu())
    return torch.cat(ps).numpy()


def salvar_atomico(obj, caminho):
    tmp = caminho.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(caminho)


def treinar(nivel, seed, tr, va, arr_tr, arr_va, tag="", epocas_max=None, log=print):
    """Treina um (nível, semente) com retomada. Devolve dict com histórico e predições de validação."""
    mapa, nomes = NIVEIS[nivel]
    k = len(nomes)
    hp = dict(HP, epocas_max=epocas_max or HP["epocas_max"])
    ytr, yva = tr.dx.map(mapa).values, va.dx.map(mapa).values
    dev = torch.device("cuda")
    fixar_sementes(seed)
    MODELOS.mkdir(parents=True, exist_ok=True)
    nome = f"cnn_nivel{nivel}_seed{seed}{tag}"
    f_ult, f_melhor = MODELOS / f"{nome}_ultimo.pt", MODELOS / f"{nome}_melhor.pt"
    meta = dict(nivel=nivel, seed=seed, hp=hp, pesos=PESOS, n_tr=len(tr), n_va=len(va), aug=AUG_VERSAO, drop_last=DROP_LAST,
                hash_split=dados.sha256(config.DATA / "splits" / "train.csv")[:12]
                + dados.sha256(config.DATA / "splits" / "val.csv")[:12])

    modelo = criar_modelo(k).to(dev)
    w = torch.tensor(pesos_classe(ytr, k), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    cabeca = list(modelo.get_classifier().parameters())
    opt = torch.optim.Adam(cabeca, lr=hp["lr_cabeca"], weight_decay=0.0)
    n_it = int(np.ceil(len(tr) / hp["batch"]))
    n_rede = hp["epocas_max"] - hp["epocas_cabeca"]
    sched = None
    est = dict(epoca=0, melhor=-1.0, melhor_ep=0, sem_melhora=0, hist=[], parou=False)

    def montar_etapa2():
        nonlocal opt, sched
        for p in modelo.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(modelo.parameters(), lr=hp["lr_rede"], weight_decay=0.0)
        total, aq = n_rede * n_it, hp["warmup"] * n_it
        f = lambda s: (s + 1) / aq if s < aq else 0.5 * (1 + np.cos(np.pi * (s - aq) / max(1, total - aq)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)

    for p in modelo.parameters():
        p.requires_grad = False
    for p in cabeca:
        p.requires_grad = True

    if f_ult.exists():
        ck = torch.load(f_ult, map_location=dev, weights_only=False)
        if ck["meta"] == meta:
            modelo.load_state_dict(ck["modelo"])
            est = ck["est"]
            if est["epoca"] >= hp["epocas_cabeca"]:
                montar_etapa2()
            opt.load_state_dict(ck["opt"])
            if sched is not None:
                sched.load_state_dict(ck["sched"])
            log(f"[{nome}] retomando da época {est['epoca']}")
        else:
            log(f"[{nome}] checkpoint com meta diferente; recomeçando")
            est = dict(epoca=0, melhor=-1.0, melhor_ep=0, sem_melhora=0, hist=[], parou=False)

    dl_va = DataLoader(DS(arr_va, yva, False), batch_size=64, shuffle=False, num_workers=config.NUM_WORKERS,
                       pin_memory=True)
    while est["epoca"] < hp["epocas_max"] and not est["parou"]:
        ep = est["epoca"]
        etapa = 1 if ep < hp["epocas_cabeca"] else 2
        if etapa == 2 and sched is None:
            montar_etapa2()
        g = torch.Generator()
        g.manual_seed(seed * 1000 + ep)             # ordem e augmentation determinísticas por época (retomada)
        dl = DataLoader(DS(arr_tr, ytr, True), batch_size=hp["batch"], shuffle=True, drop_last=DROP_LAST,
                        num_workers=config.NUM_WORKERS, pin_memory=True, worker_init_fn=seed_worker, generator=g,
                        persistent_workers=False)
        modelo.train()
        if etapa == 1:
            modelo.eval()                           # backbone congelado: BatchNorm não atualiza estatísticas
            modelo.get_classifier().train()
        t0, perda = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            l = crit(modelo(x), y)
            l.backward()
            opt.step()
            if sched is not None:
                sched.step()
            perda += l.item()
        prob = prever(modelo, dl_va, dev)
        bacc = balanced_accuracy_score(yva, prob.argmax(1))
        est["epoca"] = ep + 1
        est["hist"].append(dict(epoca=ep + 1, etapa=etapa, perda_treino=perda / len(dl), bacc_val=bacc,
                                lr=opt.param_groups[0]["lr"], segundos=time.time() - t0))
        # early stopping só conta na etapa 2 (rede inteira); a etapa 1 só aquece a cabeça
        if etapa == 2:
            if bacc > est["melhor"]:
                est["melhor"], est["melhor_ep"], est["sem_melhora"] = bacc, ep + 1, 0
                salvar_atomico({"modelo": modelo.state_dict(), "meta": meta, "epoca": ep + 1, "bacc_val": bacc}, f_melhor)
            else:
                est["sem_melhora"] += 1
            if est["sem_melhora"] >= hp["paciencia"]:
                est["parou"] = True
        log(f"[{nome}] ép {ep + 1:2d} etapa {etapa} perda {perda / len(dl):.4f} BACC val {bacc:.4f} "
            f"(melhor {est['melhor']:.4f} @ {est['melhor_ep']}) {time.time() - t0:.0f}s")
        salvar_atomico({"modelo": modelo.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched else None, "est": est, "meta": meta}, f_ult)

    # restaura o melhor checkpoint e gera as predições de validação
    ck = torch.load(f_melhor, map_location=dev, weights_only=False)
    modelo.load_state_dict(ck["modelo"])
    prob = prever(modelo, dl_va, dev)
    return dict(prob=prob, nomes=nomes, yva=yva, est=est, melhor_ep=ck["epoca"], parou_ep=est["epoca"],
                parou_antecipado=est["parou"], f_melhor=f_melhor, nome=nome, hp=hp)


def salvar_predicoes(res, va, nivel, seed, tag=""):
    PRED.mkdir(parents=True, exist_ok=True)
    out = va[["image_id", "lesion_id"]].copy()
    out["y_true"], out["y_pred"] = res["yva"], res["prob"].argmax(1)
    for j, n in enumerate(res["nomes"]):
        out[f"prob_{n}"] = res["prob"][:, j]
    assert len(out) == len(va) and np.allclose(res["prob"].sum(1), 1, atol=1e-4)
    out.to_csv(PRED / f"cnn_nivel{nivel}_seed{seed}_val{tag}.csv", index=False)
    return out
