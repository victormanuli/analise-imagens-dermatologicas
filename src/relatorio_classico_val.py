"""Relatório em PDF dos modelos clássicos, só validação (o teste não é lido)."""
import glob, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_curve, roc_auc_score)
CL7 = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NOMES = {1: ["resto", "melanoma"], 2: ["benigno", "maligno"], 3: CL7}
TIT = {1: "Nível 1: melanoma vs resto", 2: "Nível 2: maligno vs benigno", 3: "Nível 3: 7 classes"}
os.makedirs("results/figuras", exist_ok=True)
res = pd.read_csv("results/tabelas/classico_resumo_validacao.csv")
with PdfPages("results/figuras/classico_validacao.pdf") as pdf:
    fig, ax = plt.subplots(figsize=(11, 6)); ax.axis("off")
    t = res[["modelo","nivel","bacc_val","bacc_ajustada_val","bacc_val_lesao","bacc_val_predict"]].round(3).fillna("")
    ax.table(cellText=t.values, colLabels=["modelo","nível","BACC imagem (argmax)","BACC ajustada","BACC lesão","BACC predict() (só referência)"], loc="center").scale(1,1.4)
    ax.set_title("Pipeline clássico: VALIDAÇÃO (teste não usado). Decisão = argmax de prob_* (seções 10.1 e 10.4)\n"
                 "A última coluna é o predict() do SVM (função de decisão), que NÃO entra nas comparações", fontsize=11)
    pdf.savefig(fig); plt.close(fig)
    for n in (1, 2, 3):
        fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
        for ax, m in zip(axs, ("svm", "rf")):
            d = pd.read_csv(f"results/predicoes/{m}_nivel{n}_seed42_val.csv")
            cm = confusion_matrix(d.y_true, d.y_pred, normalize="true")
            ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
            k = len(NOMES[n]); ax.set_xticks(range(k)); ax.set_yticks(range(k))
            ax.set_xticklabels(NOMES[n], rotation=45); ax.set_yticklabels(NOMES[n])
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", color="white" if cm[i,j]>.5 else "black", fontsize=8)
            b = balanced_accuracy_score(d.y_true, d.y_pred)
            ax.set_title(f"{m.upper()}  BACC={b:.3f}  F1 macro={f1_score(d.y_true, d.y_pred, average='macro'):.3f}")
            ax.set_xlabel("previsto"); ax.set_ylabel("verdadeiro")
        fig.suptitle(TIT[n] + " (matriz de confusão normalizada por linha, validação)"); fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)
        if n < 3:
            fig, ax = plt.subplots(figsize=(6.5, 6))
            for m in ("svm", "rf"):
                d = pd.read_csv(f"results/predicoes/{m}_nivel{n}_seed42_val.csv")
                p = d[[c for c in d.columns if c.startswith("prob_")][1]]
                f, t_, _ = roc_curve(d.y_true, p)
                ax.plot(f, t_, label=f"{m.upper()} AUC={roc_auc_score(d.y_true, p):.3f}")
            ax.plot([0,1],[0,1],"k:"); ax.legend(); ax.set_xlabel("1 - especificidade"); ax.set_ylabel("sensibilidade")
            ax.set_title(TIT[n] + ": ROC na validação"); pdf.savefig(fig); plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(9, 5)); w = .38
            for o, m in enumerate(("svm", "rf")):
                d = pd.read_csv(f"results/predicoes/{m}_nivel3_seed42_val.csv")
                r = recall_score(d.y_true, d.y_pred, average=None)
                ax.bar(np.arange(7)+(o-.5)*w, r, w, label=m.upper())
            ax.set_xticks(range(7)); ax.set_xticklabels(CL7); ax.set_ylabel("recall"); ax.legend()
            ax.set_title("Nível 3: recall por classe na validação"); pdf.savefig(fig); plt.close(fig)
    for arq, tit in (("segmentacao_falhas_por_classe.csv","Falhas de segmentação por classe"),
                     ("segmentacao_dice_jaccard_por_classe.csv","Qualidade da segmentação (Dice e Jaccard)")):
        t = pd.read_csv(f"results/tabelas/{arq}").round(3)
        fig, ax = plt.subplots(figsize=(11, 4)); ax.axis("off")
        ax.table(cellText=t.values, colLabels=list(t.columns), loc="center").scale(1,1.4); ax.set_title(tit)
        pdf.savefig(fig); plt.close(fig)
print("ok")
