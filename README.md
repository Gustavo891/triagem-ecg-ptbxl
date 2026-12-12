# Triagem de ECG com Deep Learning (PTB-XL)

Projeto da disciplina IMD1114 – Aprendizado Profundo (UFRN). Uma CNN 1D lê o ECG de 12 derivações e dá a probabilidade de 5 condições cardíacas, como apoio ao médico:

| Classe | Condição |
| --- | --- |
| NORM | ECG normal |
| MI | Infarto do miocárdio |
| STTC | Alteração de ST/T |
| CD | Distúrbio de condução |
| HYP | Hipertrofia |

## Resultados no teste (fold 10, 2.158 ECGs)

| Modelo | Parâmetros | MCC macro | Recall de infarto | Precisão de infarto | AUC macro |
| --- | --- | --- | --- | --- | --- |
| XGBoost (66 atributos manuais) | — | 0,491 | 0,822 | 0,458 | 0,841 |
| ResNet1D | 398 mil | 0,652 | 0,835 | 0,638 | 0,923 |
| **CNN 1D** | **73 mil** | **0,665** | **0,853** | **0,648** | **0,928** |

Com calibração de Platt por classe (ajustada na validação), o erro médio de calibração (ECE) da CNN 1D caiu de 0,090 para 0,016.

## Dados

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet): 21.388 ECGs de 18.617 pacientes, 10 s, 12 derivações, sinal a 100 Hz. Divisão oficial por paciente: folds 1–8 treino, fold 9 validação, fold 10 teste.

O notebook 01 baixa o conjunto (~1,8 GB) para `ptbxl/` e gera `X_100hz.npy`, `y.npy` e `meta.csv`. Os dados não estão no repositório.

## Estrutura

```
01_dados_baseline.ipynb   download, pré-processamento e baseline clássico
02_cnn_resnet.ipynb       treino da CNN 1D e da ResNet1D
03_analise_erros.ipynb    erros por classe, subgrupos e simulação de fila de laudos
04_melhorias.ipynb        janelas de 2,5 s, ensemble de seeds e calibração
scripts/                  boosting (RF, LightGBM, XGBoost, CatBoost), métricas extras e calibração
ptbxl/modelos/            pesos treinados (CNN1D.pt, ResNet1D.pt)
resultados/               tabelas geradas pelos notebooks e scripts (npad/: resumo dos treinos no NPAD/UFRN)
figuras/                  gráficos
```

## Como rodar

```bash
pip install -r requirements.txt
```

Rode os notebooks em ordem, a partir da raiz do repositório. Depois dos notebooks 01 e 02, os scripts também rodam da raiz:

```bash
python scripts/baseline_boosting.py
python scripts/metricas_extras.py
python scripts/calibracao_cnn.py
python scripts/figura_calibracao.py
```

As redes foram treinadas numa GPU GTX 1660 (CUDA).
