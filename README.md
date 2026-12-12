# Classificação de Eletrocardiogramas utilizando Redes Neurais Convolucionais

Projeto da disciplina **IMD1114 – Aprendizado Profundo** (UFRN). Uma rede neural convolucional 1D lê o ECG de 12 derivações e estima a probabilidade de 5 condições cardíacas. O objetivo é servir de segunda opinião em locais sem cardiologista; o laudo continua com o médico.

**Resultado:** uma CNN 1D com 73 mil parâmetros chegou a **MCC macro de 0,665** no teste, contra 0,491 do melhor modelo clássico (XGBoost). Ela detecta **85% dos infartos**, e 65% dos seus alertas de infarto estão certos.

**Apresentação:** [slides no Google Slides](https://docs.google.com/presentation/d/18Lg-v4zU-Lv4cFSV5DIusOc8QvK52TYPZFZzrQ3Od4s/edit?usp=sharing)

## Problema e dados

A tarefa é uma classificação **multi-rótulo**: cada ECG recebe uma probabilidade para cada uma das 5 superclasses, e um exame pode ter mais de uma.

| Classe | Condição | Frequência |
| --- | --- | --- |
| NORM | ECG normal | 44,5% |
| MI | Infarto do miocárdio | 25,5% |
| STTC | Alteração de ST/T | 24,5% |
| CD | Distúrbio de condução | 23,0% |
| HYP | Hipertrofia | 12,4% |

Os dados são do [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/): 21.388 ECGs de 18.617 pacientes, com 10 s e 12 derivações a 100 Hz (matriz de 1.000 × 12 por exame). A divisão segue os folds oficiais, separados **por paciente**, para que nenhuma pessoa apareça em dois conjuntos:

- **Treino:** folds 1 a 8, com 17.084 ECGs.
- **Validação:** fold 9, com 2.146 ECGs. Usada para todas as escolhas: modelo, época, limiares e calibração.
- **Teste:** fold 10, com 2.158 ECGs. Usado uma única vez, no fim.

O sinal é normalizado por derivação com estatísticas do treino. Os dados não estão no repositório: o notebook 01 baixa o conjunto (cerca de 1,8 GB).

## Métricas

O foco é a **detecção**:

- **MCC** (principal): só fica alto se o modelo acerta tanto os doentes quanto os sadios; não infla com classes raras.
- **Recall:** fração dos doentes que o modelo encontra.
- **Precisão:** fração dos alertas que estavam certos.
- **ECE:** mede se as probabilidades são confiáveis.
- **AUC:** complementar, para comparar com a literatura.

O limiar de cada classe é escolhido na validação. Para MI, o limiar garante recall de 85%, porque deixar passar um infarto custa mais que um alarme falso.

## Modelos

- **Baseline clássico:** XGBoost sobre 66 atributos manuais (frequência cardíaca, intervalos RR e estatísticas por derivação). Também testamos Random Forest, LightGBM e CatBoost.
- **CNN 1D (principal):** 3 blocos de Conv1d (32→64→64 filtros, kernel 11), BatchNorm, ReLU e MaxPool; depois um pooling global (média + máximo), dropout 0,3 e 5 saídas sigmoide. São 72.933 parâmetros.
- **ResNet1D (comparação):** 13 camadas convolucionais com atalhos residuais e 398.405 parâmetros.

As redes foram treinadas com BCE com `pos_weight`, Adam e ReduceLROnPlateau, batch 128, até 30 épocas com parada antecipada pela AUC de validação, e augmentation (ruído, escala e deslocamento no tempo).

## Resultados no teste

| Métrica | XGBoost | ResNet1D | **CNN 1D** |
| --- | --- | --- | --- |
| **MCC macro** | 0,491 | 0,652 | **0,665** |
| Recall de infarto | 0,822 | 0,835 | **0,853** |
| Precisão de infarto | 0,458 | 0,638 | **0,648** |
| Infartos não detectados (de 550) | 98 | 91 | **81** |
| AUC macro | 0,841 | 0,923 | **0,928** |

A CNN 1D supera o XGBoost em recall, precisão e MCC nas 5 classes. Os maiores ganhos estão em STTC e MI, as condições que dependem da forma da onda.

**Calibração:** sem ajuste, a CNN era confiante demais. Com o Platt scaling por classe, ajustado na validação, o erro de calibração (ECE) caiu de **0,090 para 0,016**, sem mudar a ordem dos exames nem as decisões com limiar.

![Curvas de confiabilidade antes e depois da calibração](figuras/calibracao_cnn1d.png)

**Fila de laudos:** ordenando os exames pela probabilidade do modelo, o médico encontra 306 infartos nos primeiros 540 exames, contra 137 na ordem de chegada.

**Redes maiores:** no supercomputador do NPAD/UFRN, arquiteturas de até 33 milhões de parâmetros (xResNet, BiLSTM, Inception, Transformer) ficaram entre 0,919 e 0,926 de AUC e não superaram a CNN 1D.

**Limitações:**

- **Infarto lateral:** recall de 0,35.
- **ECGs com ruído:** o desempenho cai.
- **Hipertrofia:** é a classe mais fraca (MCC 0,55).
- **Generalização:** o modelo não foi testado fora do PTB-XL.

## Estrutura

```
01_dados_baseline.ipynb   download, pré-processamento e baseline clássico
02_cnn_resnet.ipynb       treino da CNN 1D e da ResNet1D
03_analise_erros.ipynb    erros por classe, subgrupos e simulação da fila de laudos
04_melhorias.ipynb        janelas de 2,5 s, ensemble de seeds e calibração
scripts/                  boosting, métricas extras e calibração
ptbxl/modelos/            pesos treinados (CNN1D.pt, ResNet1D.pt)
resultados/               tabelas geradas (resultados/npad: experimentos no NPAD)
figuras/                  gráficos
```

## Como reproduzir

```bash
git clone https://github.com/Gustavo891/triagem-ecg-ptbxl.git
cd triagem-ecg-ptbxl
pip install -r requirements.txt
```

Rode os notebooks em ordem, a partir da raiz. Depois deles, os scripts também rodam a partir da raiz, por exemplo `python scripts/calibracao_cnn.py`. Uma GPU com CUDA acelera o treino, mas não é obrigatória.

## Referências

- Wagner, P. et al. *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 2020.
- Strodthoff, N. et al. *Deep learning for ECG analysis: benchmarks and insights from PTB-XL.* IEEE JBHI, 2020.
