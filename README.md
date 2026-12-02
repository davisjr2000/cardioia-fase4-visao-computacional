# CardioIA, Fase 4: Visão Computacional

Assistente Cardiológico Virtual que classifica radiografias de tórax (Normal x Pneumonia) com CNN do zero e Transfer Learning (ResNet50).

**Integrantes:** _preencher nomes e RMs_

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `CardioIA_Fase4_Visao_Computacional.ipynb` | Parte 1 (pré-processamento), Parte 2 (CNN do zero e Transfer Learning), métricas e protótipo Gradio |
| `relatorio.md` | Relatório curto com as etapas e justificativas |
| `figuras/` | Prints das métricas, gerados ao rodar o notebook |

## Como executar

1. Abra o notebook no Google Colab.
2. *Ambiente de execução > Alterar o tipo de ambiente de execução > GPU (T4)*.
3. *Ambiente de execução > Executar tudo* (cerca de 15 a 20 minutos).
4. Na última célula do protótipo, abra o link do Gradio e envie uma imagem da pasta `amostras_teste/`.
5. A célula final baixa um `.zip` com figuras, modelos e amostras.

## Dataset

PneumoniaMNIST (MedMNIST v2, CC BY 4.0), baixado automaticamente pelo pacote `medmnist`.

> Projeto acadêmico. Não é ferramenta de diagnóstico.
