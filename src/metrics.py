"""Метрики и кросс-валидация, общие для всех лабораторных."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score


def classification_scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def regression_scores(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def scores(task, y_true, y_pred):
    if task == "clf":
        return classification_scores(y_true, y_pred)
    return regression_scores(y_true, y_pred)


def primary_metric(task):
    return "f1_macro" if task == "clf" else "rmse"


def cv_sklearn(estimator, X, y, task, scoring=None, cv=5):
    """Среднее качество на кросс-валидации. Тестовая выборка сюда не попадает."""
    if scoring is None:
        scoring = "f1_macro" if task == "clf" else "neg_root_mean_squared_error"
    splitter = StratifiedKFold(cv, shuffle=True, random_state=42) if task == "clf" else KFold(
        cv, shuffle=True, random_state=42
    )
    values = cross_val_score(estimator, X, y, scoring=scoring, cv=splitter, n_jobs=1)
    mean = float(values.mean())
    if scoring.startswith("neg_"):
        mean = -mean
    return mean


def grid_search(estimator, param_grid, X, y, task, scoring=None):
    if scoring is None:
        scoring = "f1_macro" if task == "clf" else "neg_root_mean_squared_error"
    splitter = StratifiedKFold(5, shuffle=True, random_state=42) if task == "clf" else KFold(
        5, shuffle=True, random_state=42
    )
    search = GridSearchCV(estimator, param_grid, scoring=scoring, cv=splitter, n_jobs=1, refit=True)
    search.fit(X, y)
    return search


def cv_custom(factory, X, y, task, cv=5):
    """Кросс-валидация для моделей с интерфейсом fit/predict, не обёрнутых в sklearn."""
    X = np.asarray(X)
    y = np.asarray(y)
    if task == "clf":
        folds = StratifiedKFold(cv, shuffle=True, random_state=42).split(X, y)
    else:
        folds = KFold(cv, shuffle=True, random_state=42).split(X)
    fold_scores = []
    for train_idx, valid_idx in folds:
        model = factory()
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[valid_idx])
        fold_scores.append(scores(task, y[valid_idx], pred)[primary_metric(task)])
    return float(np.mean(fold_scores))


def select_custom(factories, X, y, task):
    """Выбирает фабрику модели с лучшим качеством на кросс-валидации обучающей выборки."""
    best_name = None
    best_value = None
    table = []
    for name, factory in factories:
        value = cv_custom(factory, X, y, task)
        table.append((name, value))
        better = best_value is None or (value > best_value if task == "clf" else value < best_value)
        if better:
            best_name, best_value = name, value
    return best_name, best_value, table
