# CardioIA, Fase 4: Visão Computacional

Assistente Cardiológico Virtual que classifica radiografias de tórax (Normal x Pneumonia) com CNN do zero e Transfer Learning (ResNet50).

**Integrantes:**

| Nome | RM |
|---|---|
| Guilherme Paes Barreto Didier Garcia | RM568457 |
| Davis Roberto | RM567941 |
| Guilherme Chan | RM567722 |
| Deivid Paula da Silva Oliveira | RM566752 |

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `CardioIA_Fase4_Visao_Computacional.ipynb` | Parte 1 (pré-processamento), Parte 2 (CNN do zero e Transfer Learning), métricas e protótipo Gradio |
| `relatorio.md` | Relatório curto com as etapas e justificativas |

Os resultados (métricas, matrizes de confusão, curvas ROC e painel de previsões) já aparecem salvos no notebook, sem precisar rodar.

## Como executar

1. Abra o notebook no Google Colab.
2. *Ambiente de execução > Alterar o tipo de ambiente de execução > GPU (T4)*.
3. *Ambiente de execução > Executar tudo* (cerca de 15 a 20 minutos).
4. Na última célula do protótipo, abra o link do Gradio e envie uma imagem da pasta `amostras_teste/`.

## Dataset

PneumoniaMNIST (MedMNIST v2, CC BY 4.0), baixado automaticamente pelo pacote `medmnist`.

> Projeto acadêmico. Não é ferramenta de diagnóstico.
