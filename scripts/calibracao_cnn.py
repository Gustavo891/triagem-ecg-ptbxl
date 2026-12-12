"""Calibração da CNN 1D final (1 modelo, 32 filtros, kernel 11, dropout 0,3).

Platt por classe ajustado na validação (fold 9), medido no teste (fold 10).
Saídas:
  resultado_calibracao.csv        ECE e Brier por classe, antes e depois
  resultado_calibracao_curva.csv  curva de confiabilidade no teste (10 faixas)
"""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from metricas_extras import CLASSES, DATA, CNN1D, carregar_dados, prever

N_FAIXAS = 10
MIN_POR_FAIXA = 10


def logito(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ajustar_platt(p_va: np.ndarray, y_va: np.ndarray) -> list[LogisticRegression]:
    """Uma regressão logística por classe sobre o logito da rede (Platt)."""
    return [LogisticRegression(C=1e6).fit(logito(p_va[:, k])[:, None], y_va[:, k])
            for k in range(p_va.shape[1])]


def aplicar_platt(platt: list[LogisticRegression], p: np.ndarray) -> np.ndarray:
    return np.column_stack([m.predict_proba(logito(p[:, k])[:, None])[:, 1]
                            for k, m in enumerate(platt)])


def faixas(p: np.ndarray) -> np.ndarray:
    return np.minimum((p * N_FAIXAS).astype(int), N_FAIXAS - 1)


def ece(y: np.ndarray, p: np.ndarray) -> float:
    idx = faixas(p)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(N_FAIXAS) if (idx == b).any()))


def curva(y: np.ndarray, p: np.ndarray) -> list[dict]:
    idx = faixas(p)
    return [{'faixa': b, 'prevista': p[idx == b].mean(), 'real': y[idx == b].mean(), 'n': int((idx == b).sum())}
            for b in range(N_FAIXAS) if (idx == b).sum() >= MIN_POR_FAIXA]


def main() -> None:
    X, y, fold, media, desvio = carregar_dados()
    va, te = np.where(fold == 9)[0], np.where(fold == 10)[0]
    modelo = CNN1D(32, 11, 0.3)
    modelo.load_state_dict(torch.load(f'{DATA}/modelos/CNN1D.pt', map_location='cpu'))
    p_va, p_te = prever(modelo, X, va, media, desvio), prever(modelo, X, te, media, desvio)
    platt = ajustar_platt(p_va, y[va])
    versoes = {'sem calibração': p_te, 'calibrado (Platt)': aplicar_platt(platt, p_te)}

    linhas, pontos = [], []
    for k, classe in enumerate(CLASSES):
        yt = y[te][:, k]
        linha = {'Classe': classe}
        for nome, p in versoes.items():
            linha[f'ECE {nome}'] = ece(yt, p[:, k])
            linha[f'Brier {nome}'] = brier_score_loss(yt, p[:, k])
            m = (p[:, k] >= 0.8) & (p[:, k] < 0.95)
            linha[f'N P 0,80-0,95 {nome}'] = int(m.sum())
            linha[f'Real P 0,80-0,95 {nome}'] = yt[m].mean() if m.any() else np.nan
            pontos += [{'Classe': classe, 'Versão': nome, **c} for c in curva(yt, p[:, k])]
        linhas.append(linha)
    tab = pd.DataFrame(linhas).set_index('Classe')
    tab.loc['média'] = tab.mean(numeric_only=True)
    tab.to_csv('resultados/resultado_calibracao.csv')
    pd.DataFrame(pontos).to_csv('resultados/resultado_calibracao_curva.csv', index=False)
    print(tab.round(3).to_string())


if __name__ == '__main__':
    main()
