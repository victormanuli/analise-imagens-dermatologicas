"""Auditoria A2b (GPU T4, 1 GPU): (a) reavalia os 9 *_melhor.pt na validação e compara com as predições salvas;
(b) confere o meta dos checkpoints (augmentation v2, drop_last, hiperparâmetros, pesos timm) e o estado do otimizador/
scheduler dos *_ultimo.pt (Adam, passos por época); (c) mede o zoom real do RandomResizedCrop v2 amostrando recortes e
passando uma imagem-sonda pelo pipeline de transformações real. Só train/val; o teste não é aberto."""
import json, sys, numpy as np, pandas as pd, torch, hashlib
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from src import cnn, config
from sklearn.metrics import balanced_accuracy_score as bacc
from torch.utils.data import DataLoader
import torchvision.transforms as T
ok = True
def chk(c, msg):
    global ok
    print(("OK   " if c else "FALHA"), msg, flush=True); ok &= bool(c)
gpu = torch.cuda.get_device_name(0); print("torch", torch.__version__, gpu, "GPUs visíveis:", torch.cuda.device_count())
chk("T4" in gpu and torch.cuda.device_count() == 1, f"GPU de referência: {gpu}, 1 GPU visível")
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
va = cnn.carregar_split("val"); tr = cnn.carregar_split("train"); arr = cnn.cache_imagens("val", va)
print("=== (4b) reavaliação dos 9 checkpoints na T4 e meta")
for n in (1, 2, 3):
    mapa, nomes = cnn.NIVEIS[n]; y = va.dx.map(mapa).values
    ytr = tr.dx.map(mapa).values; w = cnn.pesos_classe(ytr, len(nomes))
    for s in (42, 43, 44):
        ck = torch.load(R / f"models/cnn_nivel{n}_seed{s}_melhor.pt", map_location="cuda", weights_only=False)
        m = cnn.criar_modelo(len(nomes)).cuda(); m.load_state_dict(ck["modelo"])
        p = cnn.prever(m, DataLoader(cnn.DS(arr, y, False), batch_size=64, shuffle=False, num_workers=2), torch.device("cuda"))
        sv = pd.read_csv(R / f"results/predicoes/cnn_nivel{n}_seed{s}_val.csv"); pc = sv[[c for c in sv.columns if c.startswith("prob_")]].values
        dp = np.abs(p - pc).max(); b_new, b_sv = bacc(y, p.argmax(1)), bacc(sv.y_true, sv.y_pred)
        chk(dp < 1e-4 and abs(b_new - b_sv) < 1e-9 and (p.argmax(1) == sv.y_pred.values).all(), f"n{n} s{s}: reavaliação na T4 reproduz a predição salva (BACC {b_new:.4f} vs {b_sv:.4f}; max|dprob| {dp:.1e}; y_pred idêntico {(p.argmax(1) == sv.y_pred.values).mean():.4f})")
        mt = ck["meta"]; hp = mt["hp"]
        chk(mt["aug"] == "v2_centercrop_antes_do_rrc" and mt["drop_last"] is False and mt["pesos"] == "efficientnet_b0.ra_in1k" and mt["nivel"] == n and mt["seed"] == s
            and hp["batch"] == 32 and hp["epocas_max"] == 30 and hp["epocas_cabeca"] == 2 and hp["lr_cabeca"] == 1e-3 and hp["lr_rede"] == 1e-4 and hp["warmup"] == 1 and hp["paciencia"] == 5 and hp["weight_decay"] == 0.0 and mt["n_tr"] == 7009 and mt["n_va"] == 1503,
            f"   meta do melhor.pt: aug={mt['aug']}, drop_last={mt['drop_last']}, hp ok, pesos {mt['pesos']}")
        j = json.load(open(R / f"results/tabelas/cnn_resumo_nivel{n}_seed{s}.json"))
        chk("T4" in j["gpu"] and j["aug"] == mt["aug"] and j["drop_last"] is False and j["melhor_epoca"] == ck["epoca"] and j["parou_antecipado"] and abs(j["bacc_val"] - b_sv) < 1e-9, f"   resumo JSON: gpu={j['gpu']}, melhor_epoca {j['melhor_epoca']} = ck {ck['epoca']}, parou na {j['ultima_epoca']}")
        h = pd.read_csv(R / f"results/tabelas/cnn_historico_nivel{n}_seed{s}.csv"); b2 = h[h.etapa == 2].bacc_val.values; mel = int(np.argmax(b2))
        chk(len(h) == j["ultima_epoca"] <= 30 and (h.etapa.values[:2] == 1).all() and (h.etapa.values[2:] == 2).all() and len(b2) - 1 - mel >= 5 and mel + 3 == j["melhor_epoca"] and abs(b2[mel] - b_sv) < 1e-9,
            f"   early stopping: {len(h)} épocas (2 da cabeça + {len(b2)}), melhor época {mel+3}, 5 sem melhora, restaurou o melhor")
        # último checkpoint: otimizador e scheduler
        cu = torch.load(R / f"models/cnn_nivel{n}_seed{s}_ultimo.pt", map_location="cpu", weights_only=False)
        pg = cu["opt"]["param_groups"][0]; sd = cu["sched"]
        passos = sd["last_epoch"]; esperado = (len(h) - 2) * int(np.ceil(7009 / 32))
        chk(pg["weight_decay"] == 0.0 and not pg.get("amsgrad", False) and pg.get("decoupled_weight_decay", False) is False and cu["meta"]["aug"] == mt["aug"] and abs(sd["base_lrs"][0] - 1e-4) < 1e-12,
            f"   último.pt: Adam (weight_decay {pg['weight_decay']}, decoupled_weight_decay {pg.get('decoupled_weight_decay')}), base lr {sd['base_lrs'][0]}, passos do scheduler {passos}")
        chk(passos == esperado, f"   passos do scheduler {passos} = {len(h)-2} épocas da etapa 2 × 220 (drop_last=False: ceil(7009/32)=220)")
    print(f"   pesos nível {n}:", np.round(w, 3).tolist(), "média", w.mean().round(3), "razão", (w.max() / w.min()).round(2))
# tipo do otimizador no código
import inspect
src = inspect.getsource(cnn.treinar); chk("torch.optim.Adam(" in src and "AdamW" not in src and src.count("weight_decay=0.0") >= 2, "src/cnn.py usa torch.optim.Adam (sem AdamW) com weight_decay=0.0")
chk(cnn.DROP_LAST is False and "drop_last=DROP_LAST" in src, "src/cnn.py: DROP_LAST=False passa ao DataLoader de treino")
for k in ("manual_seed", "cudnn.deterministic = True", "cudnn.benchmark = False", "worker_init_fn=seed_worker", "generator=g"):
    chk(k in src + inspect.getsource(cnn.fixar_sementes), f"determinismo: '{k}' presente")
print("=== (3) RandomResizedCrop v2: composição real e zoom amostrado")
comp = cnn.transformacoes(True).transforms; nomes = [type(t).__name__ for t in comp]; print("   pipeline de treino:", nomes)
i_cc, i_rrc = nomes.index("CenterCrop"), nomes.index("RandomResizedCrop")
rrc = comp[i_rrc]
chk(i_cc + 1 == i_rrc and comp[i_cc].size in (224, (224, 224), [224, 224]) and tuple(rrc.scale) == (0.7, 1.0) and tuple(rrc.ratio) == (1.0, 1.0) and rrc.size == (224, 224), f"CenterCrop(224) imediatamente antes de RandomResizedCrop(224, scale={rrc.scale}, ratio={rrc.ratio})")
chk("RandomHorizontalFlip" in nomes and "RandomVerticalFlip" in nomes and "RandomRotation" in nomes and comp[nomes.index("RandomRotation")].degrees == [-360.0, 360.0] or comp[nomes.index("RandomRotation")].degrees == [-360, 360], f"flips H e V, rotação {comp[nomes.index('RandomRotation')].degrees}")
cj = comp[nomes.index("ColorJitter")]; chk(cj.brightness == (0.9, 1.1) and cj.contrast == (0.9, 1.1) and cj.saturation is None and cj.hue is None, f"ColorJitter brilho {cj.brightness} contraste {cj.contrast}")
nm = comp[-1]; chk(tuple(np.round(nm.mean, 3)) == (0.485, 0.456, 0.406) and tuple(np.round(nm.std, 3)) == (0.229, 0.224, 0.225), "normalização ImageNet")
torch.manual_seed(0); lados = []; fb = 0
for _ in range(20000):
    i, j, hh, ww = T.RandomResizedCrop.get_params(torch.zeros(3, 224, 224), scale=(0.7, 1.0), ratio=(1.0, 1.0)); lados.append(hh); assert hh == ww
l = np.array(lados); print(f"   get_params no quadrado 224: lado médio {l.mean():.1f}, mín {l.min()}, máx {l.max()}, área média {np.mean(l**2/224**2):.3f} do quadrado, zoom médio {np.mean(224/l):.3f}x, sorteios sem zoom (lado 224) {np.mean(l==224):.3f}")
chk(abs(l.mean() - 206) < 2 and l.min() >= 186 and abs(np.mean(224 / l) - 1.086) < 0.01, "zoom v2 amostrado: lado médio ~206, mín ~187, zoom médio ~1,09x (v1: lado 221, zoom 1,01x)")
# sonda empírica pelo pipeline real (CenterCrop + RRC) em imagem 224x299 cujo valor = coluna de origem
sonda = torch.arange(299, dtype=torch.float32).view(1, 1, 299).expand(3, 224, 299).contiguous()
sonda_v = torch.arange(224, dtype=torch.float32).view(1, 224, 1).expand(3, 224, 299).contiguous()
pip = T.Compose([comp[i_cc], comp[i_rrc]]); fr = []; torch.manual_seed(1)
for _ in range(2000):
    s = torch.manual_seed(int(torch.randint(0, 10**9, (1,)))); o = pip(sonda)
    st = torch.get_rng_state(); 
    fr.append((o[0].max() - o[0].min()).item() + 1)
fr = np.array(fr); print(f"   sonda empírica (largura em pixels de origem coberta pelo recorte): média {fr.mean():.1f}, mín {fr.min():.1f}, máx {fr.max():.1f} (224 = sem zoom)")
chk(fr.max() <= 225 and fr.mean() < 215 and 180 <= fr.min(), "sonda empírica: o recorte cobre em média <215 px de 224 (zoom real), mín ≥180")
# (299-224)/2 = 37,5: o torchvision arredonda para a coluna 38
o = T.CenterCrop(224)(sonda); chk(o[0].min().item() in (37, 38) and o[0].max().item() - o[0].min().item() == 223, f"CenterCrop pega as colunas {o[0].min().item():.0f}-{o[0].max().item():.0f} do 224x299 (centro)")
print("RESULTADO GERAL (GPU):", "sem falhas" if ok else "HÁ FALHAS")
