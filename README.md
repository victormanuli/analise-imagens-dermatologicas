![Logo das Instituições](images/logos_instituicoes_colorido.png)

<h1 style="text-align:center; font-weight:bold;">
  Classificação de Lesões de Pele em Dermatoscopia: Atributos Clínicos e Deep Learning em Três Formulações
</h1>

---

## Descrição do Projeto

Este projeto foi desenvolvido como trabalho final da disciplina **Processamento de Linguagem Natural e de Imagens**, do **Bacharelado em Ciência, Tecnologia e Inovação da Ilum Escola de Ciência** (2026.2).

O objetivo é comparar duas abordagens de classificação de lesões de pele em imagens de dermatoscopia da base **HAM10000**:

* **Abordagem clássica**: processamento digital de imagens (remoção de pelos, correção de cor e segmentação) e extração de 54 atributos de assimetria, forma, cor e textura, inspirados na regra ABCD da dermatoscopia, usados em **SVM** e **Random Forest**;
* **Deep Learning**: ajuste fino de uma **EfficientNet-B0** pré-treinada no ImageNet, treinada com três sementes.

As duas abordagens foram avaliadas em três formulações do mesmo problema:

| Nível | Formulação | Classes |
| :---: | :--------- | :------ |
| 1 | Melanoma contra as demais lesões | mel × resto |
| 2 | Lesões malignas contra benignas | (mel, bcc, akiec) × (nv, bkl, vasc, df) |
| 3 | Sete categorias diagnósticas | nv, mel, bkl, bcc, akiec, vasc, df |

## Pergunta de Pesquisa

Como o desempenho de classificadores de lesões de pele varia entre as três formulações, e como uma abordagem com atributos extraídos manualmente se compara a uma CNN pré-treinada em cada uma delas?

## Dataset

O conjunto de dados utilizado é o **HAM10000** (*TSCHANDL; ROSENDAHL; KITTLER, 2018*), disponível no [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T).

Ele contém 10.015 imagens dermatoscópicas de 600×450 pixels, correspondentes a 7.470 lesões distintas, distribuídas em 7 categorias:

| Sigla | Lesão | Natureza | Imagens |
| :---: | :---- | :------: | ------: |
| nv | Nevo melanocítico | benigna | 6.705 |
| mel | Melanoma | maligna | 1.113 |
| bkl | Lesões benignas tipo ceratose | benigna | 1.099 |
| bcc | Carcinoma basocelular | maligna | 514 |
| akiec | Ceratose actínica / carcinoma intraepitelial | maligna ou pré-maligna | 327 |
| vasc | Lesões vasculares | benigna | 142 |
| df | Dermatofibroma | benigna | 115 |

## Metodologia

1. **Divisão dos Dados** - divisão **por lesão** (e não por imagem) com `StratifiedGroupKFold` (20 partes, semente 42): 70% treino, 15% validação e 15% teste, sem nenhuma lesão em mais de um conjunto.
2. **Pré-processamento** - remoção de pelos pelo método **DullRazor** e correção de cor pelo método **Shades of Gray**, aplicados a cada imagem isoladamente.
3. **Segmentação** — limiarização de **Otsu** no canal azul do RGB, com elipse central como substituta quando a segmentação falha.
4. **Extração de Atributos** - 54 atributos de assimetria, forma, tamanho, cor (HSV e Lab), textura (GLCM e LBP) e um indicador de falha de segmentação.
5. **Modelos Clássicos** - SVM (kernel RBF) e Random Forest, com 12 configurações de hiperparâmetros cada, escolhidas pela acurácia balanceada na validação.
6. **CNN** - ajuste fino da EfficientNet-B0 (`timm`) em duas etapas, com perda ponderada por 1/√n por classe, *augmentation* (giros, rotação, recorte com ampliação, brilho e contraste) e *early stopping*; sementes 42, 43 e 44.
7. **Limiares de Decisão** — escolhidos na validação: índice de Youden no nível 2 e maior limiar com sensibilidade ≥ 0,85 no nível 1.
8. **Avaliação** - acurácia balanceada (BACC), BACC ajustada ao acaso, AUC, F1 macro e *recall* por classe, com intervalos de confiança de 95% por *bootstrap* de lesões (1.000 reamostragens), diferenças pareadas entre modelos e teste de McNemar. O conjunto de teste foi lido uma única vez, depois do congelamento dos modelos.

## Principais Resultados

Acurácia balanceada no conjunto de teste (CNN na semente mediana), com IC de 95%:

| Modelo | Nível 1 | Nível 2 | Nível 3 |
| :----- | :-----: | :-----: | :-----: |
| SVM | 0,622 [0,579; 0,667] | 0,712 [0,680; 0,745] | 0,538 [0,489; 0,592] |
| Random Forest | 0,699 [0,650; 0,749] | 0,756 [0,719; 0,790] | 0,553 [0,503; 0,609] |
| **EfficientNet-B0** | **0,724** [0,676; 0,768] | **0,768** [0,733; 0,805] | **0,720** [0,670; 0,761] |

* Nas formulações binárias, a diferença de BACC entre a CNN e a Random Forest **inclui zero**; a vantagem da CNN aparece na AUC e na BACC com o limiar escolhido na validação.
* Com sete categorias, a CNN supera os modelos clássicos (+0,167 sobre a Random Forest), com os maiores ganhos em bkl, df e bcc.
* O melanoma é a categoria de menor *recall* da CNN no nível 3 (0,40), confundido sobretudo com nevos.

## Estrutura do Repositório

```text
├── src/          # scripts que geraram os resultados
├── results/      # métricas, tabelas e predições salvas (results/predicoes/)
├── notebook/     # notebook final com a análise
├── images/       # figuras do README
└── entrega/      # letter e material suplementar
```

Scripts principais em `src/`, na ordem de execução:

| Etapa | Scripts |
| :---- | :------ |
| Dados e pré-processamento | `sessao1_dados.py`, `preprocessamento.py` |
| Abordagem clássica | `sessao2_features.py`, `sessao2_modelos.py` |
| CNN | `sessao3_cnn.py`, `sessao3_comparacao.py`, `sessao3_reavalia_v1.py` |
| Limiares, teste e avaliação | `sessao4_limiares.py`, `sessao4_teste.py`, `sessao4_avaliacao.py` |

## Reprodutibilidade

* A *tag* Git **`pre-teste`** (commit `8e9335a`) marca o estado do código antes da leitura do conjunto de teste; depois dela, nenhum código ou configuração foi alterado.
* O SHA-256 de cada *checkpoint* e de cada modelo clássico foi registrado antes do teste.
* Treinos e inferências rodaram em GPU **Tesla T4**, com cuDNN determinístico e precisão fp32.
* O notebook apenas lê os resultados salvos em `results/`; ele não refaz os treinos.

## Requisitos e Execução

O projeto foi desenvolvido em **Python** e usa as seguintes bibliotecas principais:

```bash
numpy
pandas
scikit-learn
opencv-python
scikit-image
torch
torchvision
timm
matplotlib
```

Para instalar as dependências:

```bash
pip install -r requirements.txt
```

Para reproduzir a análise, execute os scripts de `src/` na ordem da tabela acima e abra o notebook em `notebook/`.

## Limitações

* Resultados obtidos em uma única divisão do HAM10000, com três sementes da CNN e uma execução de cada modelo clássico.
* A coleção de origem e a forma de confirmação do diagnóstico estão associadas ao rótulo, e não foi treinado um modelo de controle para separar esse efeito do conteúdo da lesão.
* As categorias df e vasc têm poucas imagens no teste (17 e 21), com intervalos de confiança largos.
* O efeito do pré-processamento não foi medido isoladamente, e não houve validação em conjunto externo.

## Contribuidores

* [**Aline Silva dos Santos**](https://github.com/Aline-SdS)
* [**Victor Emanuel Ruas Lima**](https://github.com/victormanuli)

## Professor Responsável

**James Moraes de Almeida**

## Referências

* CODELLA, N. et al. *Skin lesion analysis toward melanoma detection 2018: a challenge hosted by the International Skin Imaging Collaboration (ISIC)*. arXiv:1902.03368, 2019.
* FINLAYSON, G. D.; TREZZI, E. *Shades of gray and colour constancy*. **Color and Imaging Conference**, p. 37–41, 2004.
* HARALICK, R. M.; SHANMUGAM, K.; DINSTEIN, I. *Textural features for image classification*. **IEEE Transactions on Systems, Man, and Cybernetics**, v. SMC-3, n. 6, p. 610–621, 1973.
* LEE, T. et al. *DullRazor: a software approach to hair removal from images*. **Computers in Biology and Medicine**, v. 27, n. 6, p. 533–543, 1997.
* NACHBAR, F. et al. *The ABCD rule of dermatoscopy*. **Journal of the American Academy of Dermatology**, v. 30, n. 4, p. 551–559, 1994.
* OJALA, T.; PIETIKÄINEN, M.; MÄENPÄÄ, T. *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns*. **IEEE TPAMI**, v. 24, n. 7, p. 971–987, 2002.
* OTSU, N. *A threshold selection method from gray-level histograms*. **IEEE Transactions on Systems, Man, and Cybernetics**, v. 9, n. 1, p. 62–66, 1979.
* TAN, M.; LE, Q. *EfficientNet: rethinking model scaling for convolutional neural networks*. **ICML**, 2019.
* TSCHANDL, P.; ROSENDAHL, C.; KITTLER, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. **Scientific Data**, v. 5, 180161, 2018. [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).
