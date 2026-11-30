"""Textos da Sessão 5: fonte única do notebook e do relatório.

Cada bloco é uma lista de itens:
  ("md", texto)                         parágrafo(s) em markdown
  ("tab", função_de_relatorio, legenda) tabela montada por src/relatorio.py
  ("fig", "png", arquivo, legenda)      figura já salva em results/figuras/
  ("fig", "gen", função, legenda)       figura gerada por src/relatorio.py
Todo número deste arquivo vem de results/metricas.csv ou de results/tabelas/ (conferido por
src/sessao5_conferir.py). Texto sem travessões, sem negrito decorativo e sem contrastes
"não X, mas Y".
"""

B = {}

# ------------------------------------------------------------------ resumo
B["resumo"] = [("md", """Este trabalho compara duas famílias de classificadores de lesões de pele em imagens de dermatoscopia do HAM10000, em três formulações do mesmo problema: melanoma contra o resto (nível 1), maligno contra benigno (nível 2) e sete classes (nível 3). A primeira família usa features extraídas à mão (assimetria, borda, cor e textura) com SVM e Random Forest. A segunda ajusta uma EfficientNet-B0 pré-treinada no ImageNet, com três sementes por nível. As 10.015 imagens (7.470 lesões) foram divididas por lesão em 70% para treino, 15% para validação e 15% para teste (1.503 imagens, 1.118 lesões). Os limiares dos níveis 1 e 2 vieram da validação, e o teste foi lido uma vez, depois do congelamento dos modelos.

No teste, a balanced accuracy (BACC) da CNN, na semente mediana, foi 0,724 [IC 95%: 0,676; 0,768] no nível 1, 0,768 [0,733; 0,805] no nível 2 e 0,720 [0,670; 0,761] no nível 3. A Random Forest obteve 0,699, 0,756 e 0,553, e o SVM 0,622, 0,712 e 0,538. No nível 3 a CNN superou os dois modelos clássicos (diferença de 0,167 [0,104; 0,227] sobre a Random Forest). Nos níveis 1 e 2 o intervalo da diferença de BACC entre a CNN e a Random Forest inclui zero, e a CNN fica à frente em AUC e na BACC calculada no limiar escolhido na validação. Ajustada ao acaso, a BACC da CNN é 0,449, 0,537 e 0,673. Colapsar as probabilidades do modelo de 7 classes nos níveis binários não piorou a CNN, e o ganho possível é de um a dois pontos de BACC, no limite do intervalo de confiança.

O desempenho varia entre as coleções de origem, e a coleção vidir_molemax tem só 5 melanomas no teste. Os resultados valem para uma divisão única do HAM10000, que vem sobretudo de pele clara e tem rótulos de nevos em grande parte sem histologia.""")]

# ------------------------------------------------------------------ introdução
B["intro_clinico"] = [("md", """O melanoma é o tipo mais grave de câncer de pele, e distinguir lesões malignas de benignas na dermatoscopia depende da experiência de quem examina a imagem. Sistemas automáticos de classificação procuram apoiar essa decisão. Este trabalho usa o HAM10000, um conjunto público de imagens de dermatoscopia, e compara duas abordagens: classificadores clássicos sobre features extraídas à mão e uma rede neural convolucional (CNN) pré-treinada.""")]

B["intro_pergunta"] = [("md", """A pergunta de pesquisa é: como o desempenho de classificadores de lesões de pele varia entre três formulações do mesmo problema (melanoma contra o resto, maligno contra benigno e 7 classes), e como uma abordagem clássica com features extraídas à mão se compara a uma CNN pré-treinada em cada formulação?

Uma pergunta complementar pede se treinar no problema de 7 classes ajuda nos problemas binários. Para responder, somamos as probabilidades do modelo de 7 classes e obtemos as probabilidades dos níveis binários. Depois comparamos esse resultado com o de modelos treinados direto no binário.""")]

B["intro_formulacoes"] = [("md", """O nível 1 separa melanoma das outras seis classes. O nível 2 separa maligno (mel, bcc e akiec) de benigno (nv, bkl, vasc e df). O nível 3 usa as sete classes. Os níveis 1 e 2 são partições binárias diferentes dos mesmos rótulos, e o nível 3 é multiclasse. Eles não formam uma hierarquia. A classe akiec mistura lesão pré-maligna e carcinoma in situ. Seguimos o uso comum com o HAM10000 e a colocamos no grupo maligno.

Comparar métricas entre as formulações exige cuidado, porque o acaso rende valores diferentes. A balanced accuracy (BACC), que é a média do recall de cada classe, vale 0,50 num classificador sem informação nos níveis binários e 0,143 (1/7) no nível 3. Por isso reportamos também a BACC ajustada ao acaso, (BACC − acaso) / (1 − acaso), que vale 0 no acaso e 1 no acerto total.""")]

# ------------------------------------------------------------------ métodos: dados
B["dados"] = [
    ("md", """O HAM10000 (Tschandl, Rosendahl e Kittler, 2018) reúne 10.015 imagens de dermatoscopia de 600×450 pixels, de 7.470 lesões distintas. Várias lesões têm mais de uma foto. Baixamos o arquivo de metadados do Harvard Dataverse (DOI 10.7910/DVN/DBW86T, versão 4) em 16/11/2026. O SHA-256 do arquivo é de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3. Conferimos que os identificadores de imagem são únicos, que cada lesão tem um único diagnóstico e que a contagem por classe coincide com a publicada."""),
    ("tab", "t_classes", "Classes do HAM10000 e número de imagens em cada conjunto."),
    ("fig", "gen", "fig_classes", "Distribuição das classes."),
    ("md", """A classe nv tem 67% das imagens, e df e vasc têm 115 e 142. Esse desbalanceamento define o tratamento dado às classes no treino (pesos na função de perda) e a escolha da BACC como métrica principal."""),
]

B["atalhos"] = [
    ("md", """A coleção de origem (dataset) e a forma de confirmação do diagnóstico (dx_type) estão muito associadas à classe. Uma CNN poderia aprender "aparelho ou clínica → classe" e deixar de olhar a lesão. As tabelas dão a composição de cada linha em porcentagem."""),
    ("tab", "t_atalho_dataset", "Composição de cada coleção por classe (% da linha); n é o número de imagens."),
    ("tab", "t_atalho_dxtype", "Composição de cada forma de confirmação por classe (% da linha)."),
    ("md", """A confirmação por acompanhamento (follow_up) só ocorre em nevos: são 3.704 imagens, 55% de todos os nv. A confirmação por confocal só tem bkl (69 imagens), e o consenso não tem melanoma. A coleção vidir_molemax tem 94,1% de nv, nenhuma akiec e 2 bcc, e a rosendahl concentra 295 das 327 imagens de akiec. Os 1.113 melanomas têm confirmação por histologia. Isso confirma o risco de atalho. Medimos o desempenho por coleção no teste (seção de resultados), mas não treinamos um modelo de controle que exclua a coleção, então não separamos um possível atalho do efeito do conteúdo da imagem."""),
]

B["divisao"] = [
    ("md", """Dividimos os dados por lesão. Dividir por imagem colocaria fotos quase idênticas da mesma lesão no treino e no teste, um vazamento de dados que inflaria o resultado. Usamos StratifiedGroupKFold com 20 folds, embaralhado e com semente 42, estratificado por dx e agrupado por lesion_id. Os folds 0 a 2 formam o teste, os folds 3 a 5 a validação e os folds 6 a 19 o treino. A divisão é única e vale para os três níveis.

Ficaram 7.009 imagens no treino (5.230 lesões), 1.503 na validação (1.122 lesões) e 1.503 no teste (1.118 lesões), ou seja, 70,0%, 15,0% e 15,0% das imagens. Nenhuma lesão aparece em dois conjuntos, e as sete classes aparecem na validação e no teste. No treino todas as fotos entram, e os pesos de classe são calculados por imagem. Na avaliação reportamos as métricas por imagem (principal) e por lesão (média das probabilidades das fotos de cada lesão). O bootstrap reamostra lesões."""),
]

B["preproc"] = [
    ("md", """O pré-processamento age em cada imagem isolada, sem estatísticas do conjunto, a partir dos JPG originais. As imagens tratadas são gravadas em PNG, com 600×450 pixels, sem redimensionar. Primeiro removemos os pelos com o método DullRazor (Lee et al., 1997): black-hat com retângulo de 13×13 no canal cinza, limiar 20, máscara dilatada com elemento 3×3 e inpainting de Telea com raio 3. Escolhemos o limiar 20 porque o limiar 10 marcava 9% da imagem na mediana, o que apagaria textura. Com 20, a mediana é 3,4%. Depois corrigimos a cor com Shades of Gray (Finlayson e Trezzi, 2004), com norma de Minkowski p = 6. O iluminante de cada canal usa só os pixels com máximo de (R, G, B) maior que 20, para excluir a vinheta preta do dermatoscópio.

A fração de pixels tratados como pelo tem mediana de 3,4% e percentil 95 de 20%. Em 26 imagens ela passa de 50%, quase todas de couro cabeludo com pelos densos. Nelas o inpainting deixa o fundo em mosaico, mas a lesão continua visível. A CNN redimensiona e recorta para 224×224 no carregamento."""),
    ("fig", "gen", "fig_preproc", "Antes e depois do pré-processamento em três imagens de treino (poucos, médios e muitos pelos)."),
    ("md", """Nas imagens com poucos pelos a mudança principal é a cor, mais neutra depois da correção. Na imagem com muitos pelos, os fios grossos somem e a rede pigmentar fica preservada."""),
]

B["classico"] = [
    ("md", """Segmentamos a lesão com o método de Otsu no canal azul do RGB, que teve Dice mediano de 0,881 contra 0,830 do canal L do Lab em 100 imagens de treino e validação. Antes do limiar excluímos a vinheta circular. Depois aplicamos abertura e fechamento morfológicos, preenchemos buracos, descartamos os componentes que tocam a borda e mantivemos o maior componente restante. Se a máscara fica vazia, ocupa mais de 90% ou menos de 1% da imagem, usamos uma elipse central com 50% da área e marcamos seg_falhou = 1. A regra de menos de 1% foi acrescentada depois da inspeção visual, porque esses casos eram fragmentos soltos e a lesão real tinha sido descartada pela regra da borda.

A segmentação falhou em 1.949 das 8.512 imagens de treino e validação (22,9%), e em 340 das 1.503 do teste (22,6%). A taxa vai de 18,1% na nv a 45,0% na akiec. Em relação às máscaras de referência publicadas por Tschandl, que usamos só para medir a qualidade, o Dice mediano é 0,858 (média 0,780). Nas máscaras aceitas, a mediana é 0,882 (média 0,819). Essas máscaras de referência também orientaram a escolha do canal e da regra de falha, embora não entrem como features e não carreguem rótulos de classe."""),
    ("tab", "t_segmentacao", "Falhas de segmentação e qualidade do Otsu contra a máscara de referência, por classe (treino e validação)."),
    ("fig", "png", "segmentacao_amostra20.png", "Vinte imagens sorteadas com semente 42: 15 máscaras aceitas e 5 falhas."),
    ("md", """As máscaras aceitas acompanham a lesão, com subsegmentação frequente em relação à referência. As cinco falhas da amostra são lesões grandes que ocupam o campo de visão, e a elipse central é só um substituto aproximado. A causa das falhas é a regra de descartar componentes que tocam a borda."""),
    ("md", """Extraímos 54 features: 3 de assimetria, 4 de forma (circularidade, solidez, excentricidade e irregularidade da borda), 2 de tamanho (área e diâmetro equivalente em pixels), 19 de cor, 15 de textura GLCM (Haralick et al., 1973), 10 de textura LBP (Ojala et al., 2002) e seg_falhou. As features de cor são média, desvio padrão e assimetria estatística de cada canal em HSV e Lab dentro da máscara, mais o número de cores de referência da regra ABCD que ocupam ao menos 5% da lesão. As features de tamanho adaptam o D da regra ABCD e são fracas, porque dependem do zoom de cada foto.

Os modelos são SVM com kernel RBF e Random Forest, dentro de um Pipeline com imputação pela mediana, padronização e class_weight balanced, ajustado só no treino. Cada modelo teve 12 configurações. Escolhemos a melhor pela BACC na validação, calculada com a classe de maior probabilidade (argmax), que é a mesma regra da Random Forest e da CNN. O SVM usa probability=True. O predict() do scikit-learn discorda das probabilidades em 14 a 24% das imagens de validação, e por isso ele não entra em nenhuma comparação. Cada modelo clássico tem uma única execução, com semente 42."""),
    ("tab", "t_hiperparametros", "Configuração escolhida na validação para cada modelo clássico."),
    ("md", """O SVM do nível 3 escolheu C = 100, o valor máximo da grade. A grade foi fixada antes e não foi ampliada, então um valor maior de C poderia render um SVM um pouco melhor nesse nível."""),
]

B["cnn"] = [
    ("md", """Fizemos o fine-tuning da EfficientNet-B0 (Tan e Le, 2019) a partir dos pesos efficientnet_b0.ra_in1k do pacote timm, treinados no ImageNet. A entrada tem 224×224 pixels, com normalização do ImageNet. O ajuste tem duas etapas: 2 épocas só com a cabeça treinável (Adam, taxa de aprendizado 1e-3) e depois a rede inteira descongelada (Adam, taxa 1e-4, sem weight decay, scheduler cosseno com 1 época de aquecimento). O lote tem 32 imagens, e o máximo é de 30 épocas no total. O early stopping usa a BACC de validação, com paciência de 5 épocas, e restaura o melhor checkpoint. Ele só conta a partir da etapa 2.

A função de perda é a entropia cruzada ponderada, com peso 1/√n_c por classe, normalizado para média 1. O inverso puro daria uma razão de cerca de 58 vezes entre nv e df no nível 3 e costuma desestabilizar o treino. Com a raiz, a razão entre o maior e o menor peso é 2,83, 2,03 e 7,66 nos níveis 1, 2 e 3. A augmentation de treino usa giros horizontal e vertical, rotação de 0 a 360 graus, CenterCrop(224) seguido de RandomResizedCrop(224, escala de 0,7 a 1,0, proporção 1:1) e variação leve de brilho e contraste (±0,1). O CenterCrop antes do RandomResizedCrop garante zoom real: o lado do recorte vai de 187 a 224 pixels e o zoom médio é de 1,09 vez. Cada nível foi treinado com as sementes 42, 43 e 44. Para reduzir o custo de leitura de disco, as imagens ficam em cache com o lado menor em 224 pixels (224×299), e o corte quadrado acontece depois.

Todos os treinos e inferências rodaram numa GPU Tesla T4, com cudnn determinístico, geradores com semente e precisão fp32. O early stopping disparou nos 9 treinos: a melhor época ficou entre 8 e 19, e o treino parou entre as épocas 13 e 24, sem chegar ao teto de 30."""),
    ("tab", "t_cnn_treino", "Resumo dos 9 treinos da CNN."),
    ("fig", "gen", "fig_curvas", "BACC de validação por época em cada nível e semente."),
    ("md", """A BACC de validação oscila de uma época para outra, porque a validação tem 1.503 imagens e poucos exemplos de df, vasc e akiec. Isso torna o early stopping ruidoso e é uma das fontes da variação entre sementes."""),
    ("fig", "png", "cnn_augmentation_amostra.png", "Exemplos da augmentation de treino."),
    ("md", """As lesões ficam preservadas e sem achatamento. Os cantos pretos vêm da rotação."""),
    ("tab", "t_v1_v2", "BACC de validação (média ± desvio das 3 sementes) com a augmentation anterior (v1) e a oficial (v2)."),
    ("md", """A primeira versão da augmentation (v1) usava o RandomResizedCrop sem o CenterCrop e quase não fazia zoom. Corrigimos isso (v2) e retreinamos as 9 CNN. Na validação, a v2 não melhorou a BACC: ficou 0,024 abaixo nos níveis 1 e 2 e 0,014 abaixo no nível 3, o que equivale a 1 a 1,5 desvio entre sementes. Com só 3 sementes e sem intervalo de confiança, não afirmamos que a v2 é pior. Mantivemos a v2 porque ela segue a configuração planejada. A GPU quase não interfere: reavaliar os checkpoints v1 na T4 mudou a BACC em no máximo 0,003 por semente."""),
]

B["avaliacao_metodos"] = [
    ("md", """As métricas principais são a BACC (métrica oficial do ISIC em 2018 e 2019), a BACC ajustada ao acaso, o F1 macro, o recall por classe, o AUC (macro um contra todos no nível 3), a sensibilidade e a especificidade no limiar escolhido (níveis 1 e 2) e a matriz de confusão normalizada por linha. Tudo sai das predições salvas em results/predicoes/, por imagem e por lesão. A regra de decisão é o argmax das probabilidades. Nos níveis binários, o limiar 0,5 é o ponto de partida e o limiar da validação vem a seguir.

Os intervalos de confiança de 95% vêm de 1.000 reamostragens de lesões do teste (semente 42), as mesmas para todos os modelos. As comparações entre modelos usam o bootstrap pareado da diferença e, nos níveis binários, o teste de McNemar exato. Só afirmamos que um modelo supera outro quando o intervalo da diferença exclui zero. Para a CNN, reportamos a média e o desvio das 3 sementes, e os intervalos valem para a semente mediana, que é a do meio pela BACC por imagem no teste (semente 43 nos níveis 1 e 2 e semente 42 no nível 3). A semente mediana serve só para identificar uma semente representativa, e não para escolher o melhor modelo. A média das 3 sementes também é reportada.

Os limiares dos níveis 1 e 2 foram escolhidos na validação e aplicados congelados no teste. No nível 2 usamos o índice de Youden. No nível 1 usamos o maior limiar que mantém sensibilidade de ao menos 0,85 na validação. O planejamento original dizia "menor limiar com sensibilidade ≥ 0,85", mas o menor limiar possível dá sensibilidade 1 e especificidade quase nula. Adotamos a leitura clínica usual, que poupa o máximo de especificidade, e registramos a decisão antes de ler o teste. Cada modelo e cada semente tem o limiar próprio.

Antes de ler o teste, registramos o SHA-256 de cada checkpoint e de cada modelo clássico e criamos a tag Git pre-teste (commit 8e9335a). Depois dela nenhum código ou configuração mudou. A inferência rodou na T4, e os 9 checkpoints reproduziram as predições de validação salvas, com o mesmo y_pred e diferença máxima de probabilidade de 3e-8. Também ajustamos dois DummyClassifier (maioria e estratificado) como piso. Como gatilhos de suspeita de vazamento, investigaríamos uma BACC acima de 0,90 no nível 3 ou um AUC acima de 0,97 nos níveis 1 e 2."""),
]

# ------------------------------------------------------------------ resultados
B["res_validacao"] = [
    ("md", """A validação serviu para escolher os hiperparâmetros dos modelos clássicos, a época de parada da CNN e os limiares, então os valores desta tabela são um pouco otimistas."""),
    ("tab", "t_validacao", "Desempenho de validação de cada modelo."),
]

B["res_principal"] = [
    ("md", """O teste tem 1.503 imagens e 1.118 lesões. A CNN aparece na semente mediana, e a figura traz também a média das 3 sementes."""),
    ("tab", "t_final_binarios", "Resultados no teste, níveis 1 e 2 (por imagem). BACC no limiar, sensibilidade e especificidade usam o limiar congelado da validação."),
    ("tab", "t_final_nivel3", "Resultados no teste, nível 3 (por imagem)."),
    ("fig", "png", "bacc_ic_teste.png", "BACC no teste, por imagem, com IC 95% por bootstrap de lesões."),
    ("md", """No nível 1, a CNN teve BACC de 0,724 [0,676; 0,768], a Random Forest 0,699 [0,650; 0,749] e o SVM 0,622 [0,579; 0,667]. No nível 2, os valores foram 0,768 [0,733; 0,805], 0,756 [0,719; 0,790] e 0,712 [0,680; 0,745]. Nos dois níveis binários, os intervalos da CNN e da Random Forest se sobrepõem bastante. No nível 3, a CNN teve 0,720 [0,670; 0,761], contra 0,553 [0,503; 0,609] da Random Forest e 0,538 [0,489; 0,592] do SVM, e os intervalos ficam separados. A média das 3 sementes da CNN é 0,735 ± 0,020, 0,774 ± 0,017 e 0,725 ± 0,012.

O AUC da CNN é 0,861 no nível 1, 0,891 no nível 2 e 0,947 (macro) no nível 3. Os valores do teste ficaram perto dos de validação (CNN, média das sementes: 0,728, 0,783 e 0,713 na validação, 0,735, 0,774 e 0,725 no teste), sem salto que sugira vazamento. A Random Forest e o SVM caíram do nível 1 da validação para o teste (0,770 para 0,699 e 0,663 para 0,622), o que combina com o otimismo de escolher entre 12 configurações na própria validação."""),
]

B["res_formulacoes"] = [
        ("tab", "t_formulacoes_plana", "BACC e BACC ajustada ao acaso no teste, por nível (por imagem)."),
    ("md", """Pela BACC bruta, a CNN fica em 0,724, 0,768 e 0,720, e o nível 3 chega perto do nível 1 mesmo com sete classes. Pela BACC ajustada, a CNN vai de 0,449 (nível 1) a 0,537 (nível 2) e 0,673 (nível 3). O valor do nível 3 é o maior porque o acaso vale 0,143 nesse nível, e o ajuste só reescala a métrica. Ele não mostra que o nível 3 é mais fácil. Nos modelos clássicos, a BACC ajustada do nível 3 (0,478 na Random Forest e 0,461 no SVM) fica próxima da do nível 2 (0,513 e 0,424) e acima da do nível 1 (0,398 e 0,244). Nos três modelos, o nível 1 é a formulação com a menor BACC ajustada. O ganho da CNN sobre os modelos clássicos é o maior no nível 3.

O recall por classe no nível 3 mostra de onde vem o ganho da CNN. A tabela traz os valores. Em bkl (0,71 contra 0,45 e 0,47) e em df (0,94 contra 0,24 e 0,24), o recall da CNN fica acima dos modelos clássicos e os intervalos se separam. Em bcc o recall da CNN também é maior (0,62 contra 0,42 e 0,44), mas os intervalos se sobrepõem, então é uma tendência. O SVM tem recall de nv maior que a CNN (0,93 contra 0,89), e a Random Forest tem recall maior em akiec (0,63 contra 0,57) e em melanoma (0,51 contra 0,40), também com intervalos que se sobrepõem. No melanoma, o recall da CNN (0,40 [0,31; 0,49]) não supera o da Random Forest (0,51 [0,41; 0,60])."""),
    ("tab", "t_recall_classes", "Recall por classe no nível 3 (teste, por imagem, argmax) com IC 95%."),
    ("md", """O melanoma tem o menor recall da CNN entre as sete classes (168 imagens no teste). Nas classes df (17 imagens), vasc (21) e akiec (49), os intervalos são largos, e o recall de 0,94 da CNN em df tem limite inferior de 0,78."""),
]

B["res_lesao"] = [
        ("tab", "t_imagem_lesao", "BACC no teste por imagem e por lesão, com IC 95%."),
    ("md", """A BACC por lesão fica igual ou acima da BACC por imagem na maioria dos casos, com diferenças de 0,00 a 0,04. A exceção é a CNN no nível 1 (0,724 por imagem e 0,720 por lesão). Por lesão, a Random Forest passa a ficar nominalmente à frente da CNN nos níveis 1 e 2, com diferenças que incluem zero: −0,005 [−0,058; 0,048] no nível 1 e −0,006 [−0,045; 0,034] no nível 2. No nível 3, a CNN segue à frente por lesão, com +0,160 [0,092; 0,228] sobre a Random Forest. Os dois critérios levam às mesmas conclusões."""),
]

B["res_estatistica"] = [
    ("md", """Para comparar modelos usamos o bootstrap pareado da diferença, com as mesmas reamostragens de lesões para os dois modelos. A tabela traz a diferença de BACC no argmax, no limiar congelado e a diferença de AUC, todas por imagem."""),
    ("tab", "t_pareadas", "Diferenças pareadas entre modelos no teste (A − B), por imagem, com IC 95%. * indica IC que exclui zero. n.a.: o nível 3 não tem limiar."),
    ("md", """No nível 1, a Random Forest supera o SVM em BACC (+0,077 [0,037; 0,116]), e a CNN supera o SVM (+0,103 [0,055; 0,149]). A diferença entre a CNN e a Random Forest em BACC inclui zero (+0,025 [−0,023; 0,072]), e por isso não afirmamos que a CNN seja melhor nessa métrica. No AUC (+0,056 [0,021; 0,089]) e na BACC no limiar congelado (+0,067 [0,033; 0,101]), o intervalo exclui zero e a CNN fica à frente. O mesmo acontece no nível 2: a BACC da CNN sobre a Random Forest dá +0,012 [−0,022; 0,048], com AUC de +0,041 [0,017; 0,065] e BACC no limiar de +0,042 [0,013; 0,075]. Sobre o SVM, a CNN supera em BACC (+0,057 [0,020; 0,093]). A Random Forest supera o SVM em BACC no nível 2 (+0,044 [0,009; 0,076]), mas não em AUC. No nível 3, a CNN supera a Random Forest (+0,167 [0,104; 0,227]) e o SVM (+0,182 [0,112; 0,241]), enquanto a Random Forest e o SVM não se distinguem (+0,015 [−0,021; 0,050]). Resultados com a média das 3 sementes apontam na mesma direção."""),
    ("tab", "t_pareadas_lesao", "Diferenças pareadas de BACC por lesão no teste (A − B). * indica IC que exclui zero."),
    ("md", """Entre as sementes da CNN, nenhuma diferença de BACC por imagem entre sementes tem intervalo que exclua zero, com valores de 0,002 a 0,035 nos níveis 1 e 2 e até 0,021 no nível 3. A variação entre sementes é, portanto, da ordem do desvio (0,020, 0,017 e 0,012), e a semente que aparece como principal importa pouco para as conclusões."""),
    ("tab", "t_sementes", "BACC da CNN por semente no teste (por imagem), com IC 95%."),
    ("tab", "t_sementes_pareadas", "Diferenças pareadas entre sementes da CNN (BACC por imagem)."),
    ("md", """O teste de McNemar exato compara os acertos totais no limiar congelado. As fotos da mesma lesão são correlacionadas, e o p por imagem tende a ser otimista, então tomamos o p por lesão e os intervalos de bootstrap como referência."""),
    ("tab", "t_mcnemar", "Teste de McNemar exato no limiar congelado (níveis 1 e 2; CNN na semente mediana)."),
    ("md", """O McNemar e a BACC respondem a perguntas diferentes. O McNemar conta o acerto total, em que a classe nv pesa muito, e a BACC dá o mesmo peso a cada classe. Por isso os dois nem sempre concordam. No nível 1, CNN e Random Forest diferem no McNemar (p < 0,001 por imagem e p = 0,003 por lesão), enquanto o intervalo da diferença de BACC inclui zero. Entre a CNN e o SVM no nível 1, o p é 0,363 por imagem e 0,013 por lesão. Esse par mostra como a unidade de análise muda o resultado, e por isso damos mais peso à análise por lesão."""),
]

B["res_limiar"] = [
        ("tab", "t_limiares", "Limiares escolhidos na validação (modelos diretos) e sensibilidade e especificidade correspondentes na validação e no teste."),
    ("md", """No nível 1, a sensibilidade de 0,855 da validação se manteve na CNN (0,857 na semente 43, 0,857 na 42 e 0,881 na 44). Na Random Forest ficou em 0,792 [0,710; 0,864], intervalo que inclui 0,85, e no SVM em 0,762 [0,680; 0,835], abaixo de 0,85. Com o limiar congelado, a especificidade da CNN é 0,699, a da Random Forest 0,631 e a do SVM 0,724. O limiar da CNN varia de 0,015 a 0,102 entre as sementes, e cada semente recebeu o seu limiar. Na curva do teste, a especificidade com sensibilidade de ao menos 0,85 é 0,710 [0,598; 0,774] na CNN, 0,595 [0,455; 0,683] na Random Forest e 0,652 [0,543; 0,726] no SVM. Essa especificidade sai do próprio teste e não de um limiar congelado."""),
    ("tab", "t_recall_melanoma_binario", "Recall de melanoma sem limiar e com o limiar congelado do nível 1, e recall de melanoma no nível 3."),
    ("fig", "png", "roc_teste.png", "Curvas ROC no teste (níveis 1 e 2)."),
    ("md", """As curvas ROC da CNN ficam acima das dos modelos clássicos em quase toda a faixa, e o SVM e a CNN se aproximam no nível 1."""),
    ("fig", "png", "matrizes_confusao_teste.png", "Matrizes de confusão normalizadas por linha no teste."),
    ("md", """No nível 3, a diagonal da CNN é mais forte que a dos modelos clássicos em quase todas as classes. A confusão que mais pesa é melanoma previsto como nevo."""),
]

B["res_colapso"] = [
    ("md", """No experimento de colapso, somamos as probabilidades do modelo de 7 classes para obter a probabilidade de melanoma (nível 1) e de maligno, isto é, mel + bcc + akiec (nível 2). Depois escolhemos o limiar na validação pela mesma regra dos modelos diretos e comparamos os dois. Como o colapso só faz sentido com o limiar da validação, a métrica principal é a BACC no limiar congelado. A tabela traz também o AUC, a BACC por lesão e a BACC a 0,5, sem limiar. Cada célula mostra o valor direto, o valor com colapso e a diferença (colapso − direto)."""),
    ("tab", "t_colapso", "Colapso 7 → binário contra modelo treinado direto (teste). * indica IC que exclui zero."),
    ("fig", "png", "colapso_teste.png", "BACC no limiar congelado: modelo direto (círculo) e colapso (quadrado), com IC 95%."),
    ("tab", "t_colapso_sementes", "Colapso contra direto em cada semente da CNN (BACC no limiar, por imagem)."),
    ("md", """Na CNN, a diferença média (colapso − direto) da BACC no limiar é +0,019 [−0,000; 0,038] no nível 1 e +0,012 [−0,006; 0,031] no nível 2. Os dois intervalos incluem zero, ou ficam no limite dele. O AUC do nível 2 melhora com o colapso (+0,016 [0,004; 0,030]), e no nível 1 o AUC dá +0,016 [−0,000; 0,033]. Por semente, 2 das 6 diferenças excluem zero, ambas a favor do colapso (nível 1 semente 44, +0,036, e nível 2 semente 42, +0,034). No SVM as diferenças ficam perto de zero (+0,001 no nível 1 e +0,011 no nível 2). Na Random Forest, o colapso piora o AUC do nível 2 (−0,028 [−0,046; −0,011]), e a BACC no limiar não muda de forma clara.

Sem o limiar da validação, o modelo de 7 classes perde para o direto: a diferença da BACC a 0,5 é −0,059 [−0,083; −0,032] na CNN do nível 1 e −0,107 na Random Forest do nível 1. Essa queda provavelmente vem da calibração da soma das probabilidades, que não foi feita para o limiar 0,5. O AUC, que não depende do limiar, muda pouco (−0,011 na Random Forest e +0,016 na CNN do nível 1). O teste de McNemar entre colapso e direto (acerto total no limiar) também aponta em direções diferentes entre sementes e modelos. A leitura é que treinar em 7 classes não prejudicou os níveis binários na CNN e pode ter ajudado um pouco (um a dois pontos, no limite do intervalo). Na Random Forest, o treino em 7 classes não ajudou."""),
]

B["res_colecao"] = [
    ("md", """A composição do teste por coleção é muito desigual, e isso limita o que cada linha permite concluir."""),
    ("tab", "t_composicao_teste", "Imagens do teste por coleção e classe."),
    ("tab", "t_colecao", "BACC no teste por coleção de origem (argmax, por imagem), com IC 95%. Positivos: melanomas (nível 1) ou malignos (nível 2)."),
    ("fig", "png", "por_colecao_teste.png", "BACC por coleção de origem e nível (CNN: média das 3 sementes; as figuras da Sessão 4 usam ponto decimal)."),
    ("md", """Nos níveis 1 e 2, o desempenho cai na vidir_molemax. A coleção tem 585 imagens, das quais 552 são nv, 5 são melanomas e nenhuma é akiec ou bcc, e por isso tem só 5 casos positivos nos dois níveis. Com 5 positivos, a BACC dessa coleção é instável e o intervalo vai de 0,49 a 0,99 na Random Forest do nível 1. O SVM tem BACC 0,50 nos dois níveis, isto é, não detecta nenhum dos 5 melanomas com o limiar 0,5 (argmax), embora o AUC dele nessa coleção seja de 0,91 no nível 1. Esse AUC também vem de 5 positivos. Além do tamanho, o limiar congelado vem da validação, onde a mistura de coleções é outra, e pode não se transferir para uma coleção quase só de nevos. Esse resultado mistura o efeito da coleção (distribuição de classes e de aparelho) com o tamanho minúsculo do grupo, e não permite concluir que algum modelo falha nela.

Nas demais coleções, a CNN tem BACC maior ou igual à dos modelos clássicos, na maioria dos casos. No nível 3, a CNN fica em 0,64 na rosendahl, 0,70 na vidir_modern, 0,79 na vidir_molemax (que tem 5 classes) e 0,48 na vienna_dias (83 imagens). Essa última coleção tem intervalos largos em todos os modelos."""),
    ("tab", "t_dxtype", "BACC do nível 3 no teste por forma de confirmação (por imagem, com IC 95%)."),
    ("md", """Nos grupos follow_up e confocal só existe uma classe (nv e bkl), então a BACC é o recall dessa classe e não se compara com os outros grupos. A CNN acerta quase todos os nevos do grupo follow_up (0,99), e o recall de nv no teste inteiro é 0,89. Nevos acompanhados por follow_up tendem a ter aspecto típico, e essa leitura combina com o resultado, mas o dado também é compatível com um atalho de confirmação. Os números não separam as duas explicações. Entre as lesões confirmadas por histologia (grupo histo), com as 7 classes, a BACC da CNN é 0,67, abaixo dos 0,72 do teste inteiro."""),
]

B["res_erros"] = [
    ("md", """Para a análise de erros usamos a CNN do nível 3 na semente mediana (42). Fixamos a amostra antes de ver os resultados: para cada classe, 5 acertos e 5 erros sorteados com a semente 42, e não trocamos nenhum exemplo depois. Nas classes df e vasc não há 5 erros, porque o teste tem só 1 erro em df e 2 em vasc. Nesses casos entraram todos os erros."""),
    ("tab", "t_erros_amostra", "Amostra fixa de acertos e erros do nível 3 (CNN, semente 42)."),
    ("tab", "t_confusoes", "Principais confusões da CNN no nível 3 (teste)."),
    ("fig", "png", "erros_amostra_fixa.png", "Amostra fixa de acertos e erros por classe."),
    ("md", """A maior confusão é melanoma previsto como nevo: 55 melanomas, ou 32,7% da classe. Em sentido contrário, 50 nevos (5,0%) foram previstos como melanoma. Outras confusões frequentes são nv previsto como bkl (41), mel previsto como bkl (38 melanomas, 22,6%) e bkl previsto como nv (31). Os dois erros de vasc são uma lesão com ponto escuro central, prevista como nv. A amostra de df e vasc é pequena e não permite generalizar. O erro de melanoma como nevo tem peso clínico maior que o erro inverso, e a sensibilidade para melanoma é o ponto mais fraco da CNN no nível 3 (recall de 0,40)."""),
]

B["res_sanidade"] = [
    ("md", """Os 15 modelos avaliados no teste (SVM, Random Forest e 3 CNN em cada nível) superam os dois DummyClassifier, e o limite inferior do intervalo da BACC fica acima do Dummy em todos eles. Nenhum gatilho de suspeita disparou: a maior BACC do nível 3 foi 0,739 (CNN, semente 44) e o maior AUC dos níveis 1 e 2 foi 0,891."""),
    ("tab", "t_sanidade", "Checagem de sanidade e gatilhos de suspeita de vazamento (teste)."),
]

# ------------------------------------------------------------------ discussão
B["disc_pergunta"] = [("md", """Sobre as formulações, o nível 1 (melanoma contra o resto) tem a menor BACC ajustada ao acaso nos três modelos (0,244 no SVM, 0,398 na Random Forest e 0,449 na CNN), e a CNN tem o maior valor ajustado no nível 3 (0,673). O acaso muda entre as formulações, e a BACC ajustada ajuda a compará-las, mas a dificuldade clínica de cada uma é outra questão, que este trabalho não mede.

Sobre os dois métodos, o resultado depende do nível e da métrica. No nível 3, a CNN supera os dois modelos clássicos com intervalos que excluem zero. Nos níveis 1 e 2, a Random Forest com features à mão chega perto da CNN: a diferença de BACC não distingue os dois, e a vantagem da CNN aparece no AUC e na BACC com o limiar congelado. Nos problemas binários, features de assimetria, borda, cor e textura, mesmo com uma segmentação que falha em 22,9% das imagens, levam a uma BACC que o teste não distingue da de uma CNN pré-treinada. Com sete classes, essas features perdem de forma clara.

Sobre a pergunta complementar, o treino em sete classes não prejudicou os níveis binários da CNN, e o ganho possível é pequeno e incerto (um a dois pontos de BACC no limiar, com intervalos que incluem zero ou ficam no limite dele). Para a Random Forest o treino em sete classes não ajudou.""")]

B["limitacoes"] = [
        ("md", """1. Atalhos de coleção e de confirmação. A coleção e o dx_type estão ligados à classe (seção de dados). O desempenho por coleção varia bastante, e a CNN acerta quase todos os nevos confirmados por acompanhamento. Não treinamos um modelo de controle sem essas informações, então não sabemos quanto do desempenho vem do conteúdo da lesão.

2. Fototipos. O HAM10000 vem sobretudo de pele clara, de serviços na Áustria e na Austrália. Os resultados não se estendem a outros fototipos.

3. Classes pequenas. No teste, df tem 17 imagens, vasc 21 e akiec 49. Os intervalos dessas classes são largos, e a BACC e o F1 macro herdam essa incerteza. A análise de erros de df e vasc usa 1 e 2 erros.

4. Segmentação e tamanho em pixels. A segmentação falhou em 22,9% das imagens de treino e validação (22,6% no teste), com 45,0% na akiec. Nesses casos as features de forma e cor vêm de uma elipse central. As features de tamanho em pixels dependem do zoom de cada foto. O canal e a regra de falha foram escolhidos com as máscaras de referência. Em 26 imagens com pelos densos, a remoção de pelos deixa o fundo em mosaico.

5. Rótulos de nevos. A maior parte dos nv foi confirmada por acompanhamento e não por histologia (55% das imagens de nv), e nenhum melanoma ou bcc foi confirmado assim. O rótulo benigno tem, por isso, uma origem diferente do rótulo maligno.

6. Reuso da validação. A mesma validação escolheu hiperparâmetros (12 configurações por modelo clássico), a época de parada da CNN e os limiares. Os valores de validação são otimistas, e a queda da Random Forest e do SVM do nível 1 até o teste é compatível com isso. O early stopping também é ruidoso, com 1.503 imagens e poucos exemplos das classes pequenas.

7. Grade do SVM. O SVM do nível 3 escolheu C = 100, na borda da grade, e a grade não foi ampliada. O SVM do nível 3 pode estar subestimado.

8. Augmentation. A versão final (v2, com zoom real) não melhorou a BACC de validação em relação à v1 (−0,024, −0,024 e −0,014 nos três níveis, 1 a 1,5 desvio entre sementes). Não testamos a diferença no teste e não afirmamos que a v2 é pior.

9. Variação entre sementes. A BACC no teste varia de 0,722 a 0,757 no nível 1, de 0,760 a 0,794 no nível 2 e de 0,718 a 0,739 no nível 3. Nenhuma diferença entre sementes exclui zero, mas o desvio (0,012 a 0,020) é do tamanho de várias diferenças entre modelos. Os modelos clássicos têm uma única execução.

10. Limiar do nível 1. Adotamos o maior limiar com sensibilidade de ao menos 0,85 na validação, que é uma leitura do planejamento original. Outra leitura mudaria a sensibilidade e a especificidade reportadas. No teste, a sensibilidade da CNN ficou em 0,857, 0,857 e 0,881 nas três sementes. A da Random Forest foi 0,792 [0,710; 0,864], e esse intervalo inclui 0,85, então a queda é só de estimativa pontual. Só o SVM (0,762 [0,680; 0,835]) fica abaixo de 0,85.

11. Coleção vidir_molemax. A coleção tem 5 melanomas no teste. Qualquer métrica binária dentro dela é instável, e o limiar congelado vem de uma validação com outra mistura de coleções.

12. McNemar. O teste por imagem ignora a correlação entre fotos da mesma lesão e é otimista. Damos mais peso ao teste por lesão e aos intervalos de bootstrap.

13. Amostra de erros. Fixada antes do resultado, mas com só 1 e 2 erros em df e vasc.

14. Divisão única e GPU. Usamos uma única divisão treino, validação e teste e um único conjunto de 3 sementes. Treinos e inferência rodaram na T4, e as CNN da versão v1 foram treinadas numa RTX 4090."""),
]

B["conclusao"] = [("md", """Em três formulações do HAM10000, a CNN EfficientNet-B0 superou o SVM e a Random Forest com features à mão no problema de sete classes, com BACC de 0,720 contra 0,538 e 0,553. Nos problemas binários, a Random Forest chegou perto da CNN: a diferença de BACC inclui zero, e a CNN fica à frente em AUC e na BACC calculada no limiar escolhido na validação. O melanoma contra o resto teve a menor BACC ajustada ao acaso nos três modelos. Treinar em sete classes e colapsar as probabilidades não prejudicou os níveis binários da CNN e pode ter dado um ganho pequeno.

Esses resultados valem para uma divisão única do HAM10000, dependem da coleção de origem e do modo de confirmação do diagnóstico, e têm incerteza grande nas classes pequenas e na coleção vidir_molemax. A sensibilidade para melanoma continua sendo o ponto fraco dos modelos no nível 3, em que a CNN tem recall de 0,40. Um passo seguinte útil seria treinar um controle que exclua a coleção de origem e validar em um conjunto externo, como o teste oficial do ISIC 2018, ainda não usado neste trabalho.""")]

B["referencias"] = [("md", """- Codella, N. et al. (2019). Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the ISIC. arXiv:1902.03368.
- Finlayson, G. D. e Trezzi, E. (2004). Shades of Gray and Colour Constancy. Color and Imaging Conference.
- Gessert, N. et al. (2018). Skin Lesion Diagnosis using Ensembles, Unscaled Multi-Crop Evaluation and Loss Weighting. arXiv:1808.01694.
- Gessert, N. et al. (2020). Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data. MethodsX 7, 100864.
- Ha, Q., Liu, B. e Liu, F. (2020). Identifying Melanoma Images using EfficientNet Ensemble. arXiv:2010.05351.
- Haralick, R. M., Shanmugam, K. e Dinstein, I. (1973). Textural Features for Image Classification. IEEE Trans. Systems, Man, and Cybernetics 3(6), 610-621.
- Hardie, R. C. et al. (2018). Skin Lesion Segmentation and Classification for ISIC 2018 Using Traditional Classifiers with Hand-Crafted Features. arXiv:1807.07001.
- Lee, T. et al. (1997). DullRazor: A software approach to hair removal from images. Computers in Biology and Medicine 27(6), 533-543.
- Abhishek, K. et al. (2024). Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets. arXiv:2401.14497.
- Ojala, T., Pietikäinen, M. e Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI 24(7), 971-987.
- Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Trans. Systems, Man, and Cybernetics 9(1), 62-66.
- Tan, M. e Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.
- Tschandl, P., Rosendahl, C. e Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data 5, 180161.""")]
