"""Métricas além da AUC macro para Random Forest, XGBoost, CNN 1D e ResNet1D, no teste (fold 10).

Limiares escolhidos na validação (fold 9) com a mesma regra da Parte 2:
MI = maior limiar com recall >= 0,85; demais classes = limiar que maximiza F1.
Saída: resultado_metricas_extras.csv, resultado_metricas_extras_mi.csv e resultado_confusao.csv
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, recall_score, roc_auc_score)

CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
RECALL_MIN_MI = 0.85
DATA = 'ptbxl'


class CNN1D(nn.Module):
    def __init__(self, filtros=64, kernel=7, dropout=0.3, n_classes=5):
        super().__init__()

        def bloco(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(bloco(12, filtros), bloco(filtros, 2 * filtros),
                                      bloco(2 * filtros, 2 * filtros))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * filtros, n_classes))

    def forward(self, x):
        h = self.features(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


class BlocoResidual(nn.Module):
    def __init__(self, c_in, c_out, kernel, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c_out))
        self.atalho = (nn.Identity() if stride == 1 and c_in == c_out else
                       nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out)))

    def forward(self, x):
        return torch.relu(self.conv(x) + self.atalho(x))


class ResNet1D(nn.Module):
    def __init__(self, filtros=64, kernel=7, dropout=0.3, n_classes=5):
        super().__init__()
        f = filtros
        self.stem = nn.Sequential(nn.Conv1d(12, f, 15, 2, padding=7, bias=False),
                                  nn.BatchNorm1d(f), nn.ReLU())
        self.blocos = nn.Sequential(
            BlocoResidual(f, f, kernel, 1), BlocoResidual(f, f, kernel, 1),
            BlocoResidual(f, 2 * f, kernel, 2), BlocoResidual(2 * f, 2 * f, kernel, 1),
            BlocoResidual(2 * f, 4 * f, kernel, 2), BlocoResidual(4 * f, 4 * f, kernel, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * f, n_classes))

    def forward(self, x):
        h = self.blocos(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


def carregar_dados():
    X = np.load(f'{DATA}/X_100hz.npy').astype(np.float32)
    y = np.load(f'{DATA}/y.npy').astype(int)
    fold = pd.read_csv(f'{DATA}/meta.csv', index_col='ecg_id')['strat_fold'].values
    tr = fold <= 8
    media = X[tr].mean(axis=(0, 1))            # igual ao notebook 02 (float32, só treino)
    desvio = X[tr].std(axis=(0, 1)) + 1e-6
    return X, y, fold, media, desvio


@torch.no_grad()
def prever(modelo, X, idx, media, desvio, batch=512):
    modelo.eval()
    saidas = []
    for i in range(0, len(idx), batch):
        xb = ((np.asarray(X[idx[i:i + batch]], dtype=np.float32) - media) / desvio).transpose(0, 2, 1)
        saidas.append(torch.sigmoid(modelo(torch.from_numpy(xb.astype(np.float32)))).numpy())
    return np.concatenate(saidas)


def atributos_rr(ii, fs=100):
    picos, _ = find_peaks(ii, distance=int(0.3 * fs), height=0.5 * ii.max())
    rr = np.diff(picos) / fs
    if len(rr) < 2:
        return [0, 0, 0, 0, 0, len(picos)]
    return [60 / rr.mean(), rr.mean(), rr.std(), rr.min(), rr.max(), len(picos)]


def extrair_atributos(X, fs=100):
    """Os mesmos 66 atributos do notebook 01."""
    b, a = butter(2, [0.5, 40], btype='band', fs=fs)
    Xf = filtfilt(b, a, X, axis=1)
    rr = np.array([atributos_rr(s[:, 1], fs) for s in Xf])
    estat = np.concatenate([Xf.mean(1), Xf.std(1), Xf.min(1), Xf.max(1), np.ptp(Xf, axis=1)], axis=1)
    return np.concatenate([rr, estat], axis=1).astype(np.float32)


def prever_rf(X, y, fold):
    """Random Forest do notebook 01 (mesmos hiperparâmetros e seed)."""
    F = extrair_atributos(X)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight='balanced_subsample',
                                n_jobs=-1, random_state=42)
    rf.fit(F[fold <= 8], y[fold <= 8])
    prob = lambda M: np.stack([q[:, 1] for q in rf.predict_proba(M)], axis=1)
    return prob(F[fold == 9]), prob(F[fold == 10])


def prever_xgb(X, y, fold):
    """XGBoost nos 66 atributos (melhor boosting na validação; ver baseline_boosting.py)."""
    from baseline_boosting import por_classe, treinar_xgb
    F = extrair_atributos(X)
    tr, va, te = fold <= 8, fold == 9, fold == 10
    return por_classe(treinar_xgb, F[tr], y[tr], F[va], y[va], F[te])


def contagens(y_true, pred, nome):
    linhas = []
    for k, c in enumerate(CLASSES):
        yt, pr = y_true[:, k] == 1, pred[:, k]
        linhas.append({'Modelo': nome, 'Classe': c, 'VP': int((pr & yt).sum()), 'FP': int((pr & ~yt).sum()),
                       'FN': int((~pr & yt).sum()), 'VN': int((~pr & ~yt).sum())})
    return linhas


def escolher_limiares(y_true, p):
    grade = np.linspace(0.02, 0.98, 49)
    limiares = []
    for k, classe in enumerate(CLASSES):
        if classe == 'MI':
            ok = [t for t in grade if recall_score(y_true[:, k], p[:, k] >= t, zero_division=0) >= RECALL_MIN_MI]
            limiares.append(max(ok) if ok else grade[0])
        else:
            f1s = [f1_score(y_true[:, k], p[:, k] >= t, zero_division=0) for t in grade]
            limiares.append(grade[int(np.argmax(f1s))])
    return np.array(limiares)


def fmax(y_true, p):
    """Fmax centrado na amostra (Strodthoff et al. 2020, benchmark PTB-XL)."""
    melhor = 0.0
    for t in np.linspace(0.01, 0.99, 99):
        pred = p >= t
        tem_pred = pred.sum(1) > 0
        if not tem_pred.any():
            continue
        tp = (pred & (y_true == 1)).sum(1)
        prec = (tp[tem_pred] / pred[tem_pred].sum(1)).mean()
        rec = (tp / np.maximum(y_true.sum(1), 1)).mean()
        if prec + rec > 0:
            melhor = max(melhor, 2 * prec * rec / (prec + rec))
    return melhor


def por_classe(y_true, p, lim, beta=2):
    linhas = {}
    for k, c in enumerate(CLASSES):
        yt, pr = y_true[:, k], p[:, k] >= lim[k]
        tp = int((pr & (yt == 1)).sum()); fp = int((pr & (yt == 0)).sum())
        fn = int((~pr & (yt == 1)).sum()); tn = int((~pr & (yt == 0)).sum())
        b2 = beta ** 2
        linhas[c] = {
            'Prevalência': yt.mean(),
            'AUROC': roc_auc_score(yt, p[:, k]),
            'AUPRC': average_precision_score(yt, p[:, k]),
            'Limiar': lim[k],
            'Sensibilidade': tp / (tp + fn),
            'Especificidade': tn / (tn + fp),
            'VPP (precisão)': tp / max(tp + fp, 1),
            'VPN': tn / max(tn + fn, 1),
            'F1': 2 * tp / max(2 * tp + fp + fn, 1),
            'F2': (1 + b2) * tp / max((1 + b2) * tp + b2 * fn + fp, 1),
            'G2': tp / max(tp + fp + b2 * fn, 1),
            'MCC': matthews_corrcoef(yt, pr),
            'Brier': brier_score_loss(yt, p[:, k]),
        }
    tabela = pd.DataFrame(linhas).T
    tabela.loc['macro'] = tabela.mean()
    return tabela


def beneficio_liquido(yt, p, limiar):
    """Decision curve analysis (Vickers & Elkin 2006): benefício por paciente."""
    n = len(yt)
    pr = p >= limiar
    tp = (pr & (yt == 1)).sum(); fp = (pr & (yt == 0)).sum()
    w = limiar / (1 - limiar)
    modelo = tp / n - fp / n * w
    todos = yt.mean() - (1 - yt.mean()) * w
    return modelo, todos


def bootstrap_mcc(yt, pr, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        vals.append(matthews_corrcoef(yt[i], pr[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    X, y, fold, media, desvio = carregar_dados()
    va, te = np.where(fold == 9)[0], np.where(fold == 10)[0]
    probs = {'Random Forest': prever_rf(X, y, fold), 'XGBoost': prever_xgb(X, y, fold)}
    for nome, modelo, arquivo in [('ResNet1D', ResNet1D(32, 5, 0.2), 'ResNet1D'),
                                  ('CNN 1D', CNN1D(32, 11, 0.3), 'CNN1D')]:
        modelo.load_state_dict(torch.load(f'{DATA}/modelos/{arquivo}.pt', map_location='cpu'))
        probs[nome] = (prever(modelo, X, va, media, desvio), prever(modelo, X, te, media, desvio))
    tabelas, resumo_mi, confusao = [], [], []
    for nome, (p_va, p_te) in probs.items():
        lim = escolher_limiares(y[va], p_va)
        tab = por_classe(y[te], p_te, lim)
        pred = p_te >= lim
        confusao += contagens(y[te], pred, nome)
        extras = {
            'Fmax (amostra)': fmax(y[te], p_te),
            'Hamming loss': (pred != y[te]).mean(),
            'Acerto exato (subset accuracy)': (pred == y[te]).all(1).mean(),
            'MCC micro': matthews_corrcoef(y[te].ravel(), pred.ravel()),
        }
        k = CLASSES.index('MI')
        ic = bootstrap_mcc(y[te][:, k], pred[:, k])
        alertas = pred[:, k].sum() / max((pred[:, k] & (y[te][:, k] == 1)).sum(), 1)
        nb = {t: beneficio_liquido(y[te][:, k], p_te[:, k], t) for t in (0.1, 0.2, 0.34)}
        resumo_mi.append({'Modelo': nome, 'MCC MI': tab.loc['MI', 'MCC'], 'IC95 inf': ic[0], 'IC95 sup': ic[1],
                          'Alertas por infarto achado': alertas,
                          **{f'Benefício líquido p={t} (modelo / todos)': f'{m:.3f} / {a:.3f}' for t, (m, a) in nb.items()}})
        print(f'\n=== {nome} ===')
        print(tab.round(3).to_string())
        print({c: round(v, 3) for c, v in extras.items()})
        tab = tab.assign(Modelo=nome)
        for c, v in extras.items():
            tab.loc[c] = np.nan
            tab.loc[c, 'AUROC'] = v
            tab.loc[c, 'Modelo'] = nome
        tabelas.append(tab)
    pd.concat(tabelas).to_csv('resultados/resultado_metricas_extras.csv')
    pd.DataFrame(confusao).to_csv('resultados/resultado_confusao.csv', index=False)
    print(pd.DataFrame(confusao).to_string(index=False))
    mi = pd.DataFrame(resumo_mi)
    mi.to_csv('resultados/resultado_metricas_extras_mi.csv', index=False)
    print('\n' + mi.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
