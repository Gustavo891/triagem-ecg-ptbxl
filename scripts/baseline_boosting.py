"""Baseline com boosting (LightGBM, XGBoost, CatBoost) nos mesmos 66 atributos do Random Forest.

Um modelo binário por classe. Early stopping na validação (fold 9), que também escolhe os limiares
(mesma regra da Parte 2). Teste (fold 10) só no fim. Saída: resultado_boosting.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from xgboost import XGBClassifier

from metricas_extras import CLASSES, DATA, escolher_limiares, extrair_atributos

SEED = 42


def treinar_lgbm(Ftr, ytr, Fva, yva):
    m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, random_state=SEED, verbose=-1)
    m.fit(Ftr, ytr, eval_set=[(Fva, yva)], eval_metric='auc',
          callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    return m


def treinar_xgb(Ftr, ytr, Fva, yva):
    m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                      eval_metric='auc', early_stopping_rounds=100, random_state=SEED, tree_method='hist')
    m.fit(Ftr, ytr, eval_set=[(Fva, yva)], verbose=False)
    return m


def treinar_cat(Ftr, ytr, Fva, yva):
    m = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, eval_metric='AUC',
                           random_seed=SEED, verbose=False, early_stopping_rounds=150)
    m.fit(Ftr, ytr, eval_set=(Fva, yva))
    return m


def por_classe(treinar, Ftr, ytr, Fva, yva, Fte):
    p_va, p_te = np.zeros((len(Fva), 5)), np.zeros((len(Fte), 5))
    for k in range(5):
        m = treinar(Ftr, ytr[:, k], Fva, yva[:, k])
        p_va[:, k] = m.predict_proba(Fva)[:, 1]
        p_te[:, k] = m.predict_proba(Fte)[:, 1]
    return p_va, p_te


def random_forest(Ftr, ytr, Fva, yva, Fte):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight='balanced_subsample',
                                n_jobs=-1, random_state=SEED).fit(Ftr, ytr)
    prob = lambda M: np.stack([q[:, 1] for q in rf.predict_proba(M)], axis=1)
    return prob(Fva), prob(Fte)


def resumo(nome, y_va, y_te, p_va, p_te, segundos):
    lim = escolher_limiares(y_va, p_va)
    pred = p_te >= lim
    mi = CLASSES.index('MI')
    tp = (pred[:, mi] & (y_te[:, mi] == 1)).sum()
    return {
        'Modelo': nome,
        'AUC val': roc_auc_score(y_va, p_va, average='macro'),
        'AUC teste': roc_auc_score(y_te, p_te, average='macro'),
        'MCC macro': np.mean([matthews_corrcoef(y_te[:, k], pred[:, k]) for k in range(5)]),
        'Recall MI': tp / y_te[:, mi].sum(),
        'Precisão MI': tp / max(pred[:, mi].sum(), 1),
        **{f'AUC {c}': roc_auc_score(y_te[:, k], p_te[:, k]) for k, c in enumerate(CLASSES)},
        'Segundos': segundos,
    }


def main():
    X = np.load(f'{DATA}/X_100hz.npy').astype(np.float32)
    y = np.load(f'{DATA}/y.npy').astype(int)
    fold = pd.read_csv(f'{DATA}/meta.csv', index_col='ecg_id')['strat_fold'].values
    F = extrair_atributos(X)
    tr, va, te = fold <= 8, fold == 9, fold == 10
    args = (F[tr], y[tr], F[va], y[va], F[te])
    linhas = []
    for nome, fn in [('Random Forest', random_forest),
                     ('LightGBM', lambda *a: por_classe(treinar_lgbm, *a)),
                     ('XGBoost', lambda *a: por_classe(treinar_xgb, *a)),
                     ('CatBoost', lambda *a: por_classe(treinar_cat, *a))]:
        t0 = time.time()
        p_va, p_te = fn(*args)
        linhas.append(resumo(nome, y[va], y[te], p_va, p_te, time.time() - t0))
        print(f"{nome:14s} AUC val {linhas[-1]['AUC val']:.3f} | AUC teste {linhas[-1]['AUC teste']:.3f} | "
              f"MCC {linhas[-1]['MCC macro']:.3f} | {linhas[-1]['Segundos']:.0f}s", flush=True)
    tabela = pd.DataFrame(linhas).set_index('Modelo')
    tabela.to_csv('resultados/resultado_boosting.csv')
    print(tabela.round(3).to_string())


if __name__ == '__main__':
    main()
