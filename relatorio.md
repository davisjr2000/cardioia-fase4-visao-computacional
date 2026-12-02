# CardioIA, Fase 4: Relatório de Pré-processamento e Classificação

**Integrantes:**

| Nome | RM |
|---|---|
| Guilherme Paes Barreto Didier Garcia | RM568457 |
| Davis Roberto | RM567941 |
| Guilherme Chan | RM567722 |
| Deivid Paula da Silva Oliveira | RM566752 |

## 1. Objetivo

Construir um protótipo de Assistente Cardiológico Virtual que classifica radiografias de tórax em **Normal** ou **Pneumonia**, comparando uma CNN treinada do zero com Transfer Learning (ResNet50), e apresentar o resultado em uma interface simples.

## 2. Dataset

**PneumoniaMNIST** (MedMNIST v2, licença CC BY 4.0), derivado das radiografias pediátricas de Kermany et al. (2018). São 5.856 imagens em escala de cinza, usadas em 128x128 pixels.

| Conjunto | Imagens | Normal | Pneumonia |
|---|---|---|---|
| Treino | 4.708 | 1.214 | 3.494 |
| Validação | 524 | 135 | 389 |
| Teste | 624 | 234 | 390 |

**Por que não o NIH Chest X-ray:** tem cerca de 42 GB e é multi-rótulo (14 achados por imagem), o que tornaria o protótipo lento e a avaliação mais confusa. O PneumoniaMNIST é binário, padronizado e já vem com divisão oficial sem imagens repetidas entre os conjuntos. Pneumonia também é relevante em cardiologia, como diagnóstico diferencial de dispneia e de insuficiência cardíaca descompensada.

## 3. Pipeline de pré-processamento

| Etapa | O que foi feito | Justificativa |
|---|---|---|
| Redimensionamento | 128x128 para a CNN do zero; 224x224 para a ResNet50 | 128 preserva detalhe com custo baixo; 224 é a entrada nativa da ResNet50 |
| Normalização | Pixels em [0,1] (do zero); subtração da média da ImageNet (ResNet50) | Estabiliza o treino; o modelo pré-treinado espera a normalização do seu treino original |
| Conversão de formatos | uint8 para float32; 1 canal para 3 canais (RGB); NPZ para `tf.data`; exportação em PNG e NPZ | A ResNet50 exige 3 canais; `tf.data` carrega em lotes sem estourar memória; PNGs alimentam o protótipo |
| Divisão | Treino, validação e teste oficiais | Validação para early stopping e escolha do modelo; teste usado só na avaliação final |
| Desbalanceamento | Pesos de classe (`balanced`) | Cerca de 74% das imagens de treino são pneumonia; os pesos evitam que o modelo ignore a classe Normal |
| Aumento de dados | Rotação, zoom e deslocamento leves, só no treino | Simula variação de posicionamento. Não usamos espelhamento horizontal porque o tórax não é simétrico |

## 4. Modelos

**CNN do zero:** 4 blocos convolucionais (32, 64, 128 e 128 filtros, cada um com duas camadas Conv + BatchNorm + ReLU e MaxPooling), Global Average Pooling, Dropout de 0,4 e saída sigmoide. Otimizador Adam (1e-3), até 30 épocas com early stopping pela AUC de validação.

**Transfer Learning (ResNet50, ImageNet):** em duas fases. Primeiro, base congelada e treino só da cabeça (Adam 1e-3, 10 épocas). Depois, fine-tuning do estágio `conv5` com taxa de 1e-5, mantendo o BatchNorm congelado.

## 5. Resultados no conjunto de teste

Treino em GPU NVIDIA L4 no Google Colab. Classe positiva: Pneumonia; limiar de decisão 0,5; 624 imagens de teste (234 normais, 390 com pneumonia).

| Modelo | Acurácia | Precisão | Recall | F1-score | AUC |
|---|---|---|---|---|---|
| CNN do zero | 0,9167 | 0,8858 | 0,9949 | 0,9372 | 0,9810 |
| ResNet50 (Transfer Learning) | **0,9631** | **0,9693** | 0,9718 | **0,9706** | **0,9879** |

**Matrizes de confusão (linhas = real, colunas = previsto):**

| | CNN do zero: Normal | CNN do zero: Pneumonia | ResNet50: Normal | ResNet50: Pneumonia |
|---|---|---|---|---|
| **Normal** | 184 | 50 | 222 | 12 |
| **Pneumonia** | 2 | 388 | 11 | 379 |

Figuras: matrizes de confusão e curvas ROC (`05_metricas_cnn_zero.png`, `07_metricas_resnet50.png`), comparação (`08_comparacao.png`) e painel do protótipo (`09_painel_prototipo.png`).

**Análise:** o Transfer Learning venceu em acurácia, precisão, F1 e AUC, e também teve a maior AUC na validação (0,997 contra 0,996), por isso é o modelo usado no protótipo. A CNN do zero quase não deixa passar pneumonia (recall de 0,995, só 2 casos perdidos), mas classifica 50 dos 234 pacientes normais como doentes (recall de Normal de 0,79), o que geraria muitos alarmes falsos. A ResNet50 equilibra os dois erros: 12 falsos positivos e 11 falsos negativos. Em um cenário de triagem que priorize não perder casos, reduzir o limiar da ResNet50 abaixo de 0,5 aproximaria o recall do obtido pela CNN do zero, mantendo menos falsos positivos.

## 6. Protótipo

O notebook apresenta os resultados de duas formas: um painel com imagens de teste mostrando rótulo real, previsão e confiança, e uma interface Gradio em que o usuário envia uma radiografia e recebe a classe e a probabilidade de pneumonia. O modelo do protótipo é escolhido pela AUC na validação, não no teste.

## 7. Limitações e uso responsável

- Imagens apenas pediátricas e de um único centro; o modelo não deve ser aplicado a adultos ou a outros hospitais sem nova validação.
- Resolução reduzida e rótulo binário: não detecta outros achados (cardiomegalia, derrame pleural etc.).
- Em triagem, o recall de pneumonia é a métrica mais crítica; o limiar de 0,5 pode ser ajustado para priorizar sensibilidade.
- Ferramenta de apoio acadêmico, sem valor diagnóstico. Os dados são públicos e anonimizados.

## Referências

- Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.
- Kermany, D. et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 2018.
- He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
