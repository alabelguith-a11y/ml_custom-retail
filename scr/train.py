"""
Compare classifiers for churn, check overfitting, save the chosen model.

Tuning and model choice use cross-validation on the June customers only.
The September customers are scored once, at the end.
"""

import json
from datetime import datetime

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     learning_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn_data import FEATURES, OUT_DIR, ROOT

CV = StratifiedKFold(5, shuffle=True, random_state=42)
MAX_GAP = 0.05   # training AUC may exceed validation AUC by this much before we call it overfitting

MODELS = {
    'Logistic regression': (LogisticRegression(max_iter=2000), {'model__C': [0.01, 0.1, 1, 10]}),
    'KNN': (KNeighborsClassifier(), {'model__n_neighbors': [5, 25, 75, 151]}),
    'Decision tree': (DecisionTreeClassifier(random_state=42),
                      {'model__max_depth': [3, 5, None], 'model__min_samples_leaf': [1, 25, 75]}),
    'SVM (RBF)': (CalibratedClassifierCV(SVC(), ensemble=False, cv=3),
                  {'model__estimator__C': [0.1, 1, 10]}),
    'Random forest': (RandomForestClassifier(n_estimators=300, random_state=42),
                      {'model__max_depth': [4, 8, None], 'model__min_samples_leaf': [1, 10, 30]}),
    'XGBoost': (XGBClassifier(n_estimators=150, subsample=0.8, random_state=42, n_jobs=1),
                {'model__max_depth': [2, 3, 6], 'model__learning_rate': [0.03, 0.1]}),
}


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ('log', FunctionTransformer(np.log1p)),   # money and counts are very skewed
        ('scale', StandardScaler()),
        ('model', model),
    ])


def test_scores(y, proba) -> dict:
    pred = proba >= 0.5
    rng = np.random.default_rng(42)
    boot = [roc_auc_score(y[i], proba[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
    return {
        'test_auc': roc_auc_score(y, proba),
        'test_auc_low': np.percentile(boot, 2.5), 'test_auc_high': np.percentile(boot, 97.5),
        'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred),
        'recall': recall_score(y, pred), 'f1': f1_score(y, pred),
        'brier': brier_score_loss(y, proba),
    }


def choose(table: pd.DataFrame) -> str:
    """Among models within one standard error of the best CV score, take the least overfitted."""
    best = table.loc[table['cv_auc'].idxmax()]
    close = table[table['cv_auc'] >= best['cv_auc'] - best['cv_std'] / np.sqrt(CV.n_splits)]
    return close['gap'].idxmin()


def style(ax, title):
    ax.set_title(title, loc='left', fontsize=12)
    ax.grid(color='#e6e5e0', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def plot_comparison(table: pd.DataFrame, path) -> None:
    t = table.sort_values('cv_auc')
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(t))
    ax.hlines(y, t[['train_auc', 'cv_auc', 'test_auc']].min(axis=1),
              t[['train_auc', 'cv_auc', 'test_auc']].max(axis=1), color='#c3c2b7', linewidth=2)
    for col, color, marker, label in [('train_auc', '#257de0', 'o', 'Training folds'),
                                      ('cv_auc', '#f47230', 's', 'Cross-validation'),
                                      ('test_auc', '#00b894', 'D', 'September test')]:
        ax.scatter(t[col], y, color=color, marker=marker, s=70, label=label, zorder=3,
                   edgecolor='white', linewidth=1.5)
    ax.set_yticks(y, t.index)
    ax.set_xlabel('AUC (0.5 = guessing, 1.0 = perfect)')
    style(ax, 'A long line between training and the rest means overfitting')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_learning_curve(name, model, X, y, path) -> None:
    sizes, train, val = learning_curve(model, X, y, cv=CV, scoring='roc_auc', n_jobs=8,
                                       train_sizes=np.linspace(0.1, 1, 7), shuffle=True, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for scores, color, label in [(train, '#257de0', 'Training'), (val, '#f47230', 'Validation')]:
        m, sd = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, m, color=color, linewidth=2, marker='o', label=label)
        ax.fill_between(sizes, m - sd, m + sd, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel('Training customers')
    ax.set_ylabel('AUC')
    style(ax, f'Learning curve: {name}')
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    train = pd.read_csv(OUT_DIR / 'train.csv', index_col='CustomerID')
    test = pd.read_csv(OUT_DIR / 'test.csv', index_col='CustomerID')
    X, y = train[FEATURES], train['Churn'].to_numpy()
    X_test, y_test = test[FEATURES], test['Churn'].to_numpy()

    rows, fitted = {}, {}
    for name, (model, grid) in MODELS.items():
        search = GridSearchCV(make_pipeline(model), grid, cv=CV, scoring='roc_auc',
                              return_train_score=True, n_jobs=8).fit(X, y)
        i, res = search.best_index_, search.cv_results_
        rows[name] = {
            'train_auc': res['mean_train_score'][i], 'cv_auc': res['mean_test_score'][i],
            'cv_std': res['std_test_score'][i],
            'gap': res['mean_train_score'][i] - res['mean_test_score'][i],
            **test_scores(y_test, search.predict_proba(X_test)[:, 1]),
            'params': {k.split('__')[-1]: v for k, v in search.best_params_.items()},
        }
        fitted[name] = search.best_estimator_
    table = pd.DataFrame(rows).T.infer_objects().sort_values('cv_auc', ascending=False)
    table['overfit'] = table['gap'] > MAX_GAP
    chosen = choose(table)

    # Comparison points: a one-column model, an unlimited tree, and shuffled answers.
    simple = LogisticRegression().fit(X[['recency_days']], y)
    deep = make_pipeline(DecisionTreeClassifier(random_state=42)).fit(X, y)
    shuffled = np.random.default_rng(42).permutation(y)
    proba = fitted[chosen].predict_proba(X_test)[:, 1]
    checks = {
        'recency_only_test_auc': roc_auc_score(y_test, simple.predict_proba(X_test[['recency_days']])[:, 1]),
        'majority_class_accuracy': max(y_test.mean(), 1 - y_test.mean()),
        'unlimited_tree_train_auc': roc_auc_score(y, deep.predict_proba(X)[:, 1]),
        'unlimited_tree_test_auc': roc_auc_score(y_test, deep.predict_proba(X_test)[:, 1]),
        'shuffled_answers_cv_auc': cross_val_score(fitted[chosen], X, shuffled, cv=CV, scoring='roc_auc').mean(),
        'best_single_column_auc': max(max(a, 1 - a) for a in (roc_auc_score(y, X[c]) for c in FEATURES)),
    }

    plot_comparison(table, ROOT / 'reports/model_comparison.png')
    plot_learning_curve(chosen, fitted[chosen], X, y, ROOT / 'reports/learning_curve.png')
    joblib.dump(fitted[chosen], ROOT / 'models/churn_model.joblib')
    # For real use: same settings, all data. It has no test score of its own, so the app does not use it.
    final = clone(fitted[chosen]).fit(pd.concat([X, X_test]), np.concatenate([y, y_test]))
    joblib.dump(final, ROOT / 'models/churn_model_final.joblib')
    (ROOT / 'models/results/churn_comparison.json').write_text(json.dumps({
        'created': datetime.now().isoformat(timespec='seconds'),
        'chosen': chosen, 'train_rows': len(X), 'test_rows': len(X_test),
        'confusion_matrix': confusion_matrix(y_test, proba >= 0.5).tolist(),
        'checks': checks, 'models': table.to_dict('index'),
    }, indent=2, default=float))

    print(table.drop(columns=['params', 'test_auc_low', 'test_auc_high']).round(3).to_string())
    print('params', table['params'].to_dict())
    print('checks', {k: round(v, 3) for k, v in checks.items()})
    print('chosen:', chosen)


if __name__ == '__main__':
    main()
