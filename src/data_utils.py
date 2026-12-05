"""Загрузка данных, единое разбиение и подготовка признаков."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RANDOM_STATE = 42
TEST_SIZE = 0.25

THYROID_COLUMNS = [
    "t3_resin",
    "thyroxin",
    "triiodothyronine",
    "tsh",
    "tsh_diff",
]
CLASS_MAP = {1: "normal", 2: "hyper", 3: "hypo"}

ESTATE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_mrt",
    "n_stores",
    "latitude",
    "longitude",
]


def signed_log1p(values):
    """Логарифм с сохранением знака: нужен, потому что разность TSH бывает отрицательной."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def load_thyroid():
    frame = pd.read_csv(
        DATA / "new-thyroid.data",
        header=None,
        names=["label", *THYROID_COLUMNS],
    )
    frame["diagnosis"] = frame["label"].map(CLASS_MAP)
    return frame


def load_estate():
    frame = pd.read_csv(DATA / "real_estate_valuation.csv")
    frame = frame.rename(
        columns={
            "X1 transaction date": "transaction_date",
            "X2 house age": "house_age",
            "X3 distance to the nearest MRT station": "distance_mrt",
            "X4 number of convenience stores": "n_stores",
            "X5 latitude": "latitude",
            "X6 longitude": "longitude",
            "Y house price of unit area": "price",
        }
    )
    return frame.drop(columns=["No"])


def split_xy(X, y, stratify=None):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


def classification_frames():
    frame = load_thyroid()
    X = frame[THYROID_COLUMNS].to_numpy(dtype=float)
    y = frame["diagnosis"].to_numpy()
    return split_xy(X, y, stratify=y)


def regression_frames():
    frame = load_estate()
    X = frame[ESTATE_COLUMNS].to_numpy(dtype=float)
    y = frame["price"].to_numpy(dtype=float)
    return split_xy(X, y, stratify=None)


def engineer_classification(X):
    """Новые признаки: отношение T4/T3 и логарифмы гормонов, у которых длинный правый хвост."""
    X = np.asarray(X, dtype=float)
    t3_resin, thyroxin, triiodothyronine, tsh, tsh_diff = [X[:, i] for i in range(5)]
    ratio = thyroxin / (triiodothyronine + 1e-6)
    extra = np.column_stack([ratio, signed_log1p(tsh), signed_log1p(tsh_diff)])
    return np.column_stack([X, extra])


def engineer_regression(X, mode="log_distance"):
    """Варианты признаков цены жилья.

    raw — как в файле.
    log_distance — расстояние до метро заменяется на log1p (распределение сильно скошено).
    both — исходное расстояние и логарифм вместе.
    """
    X = np.asarray(X, dtype=float)
    date, age, dist, stores, lat, lon = [X[:, i] for i in range(6)]
    log_dist = np.log1p(dist)
    if mode == "raw":
        return X.copy()
    if mode == "log_distance":
        return np.column_stack([date, age, log_dist, stores, lat, lon])
    if mode == "both":
        return np.column_stack([date, age, dist, log_dist, stores, lat, lon])
    raise ValueError(mode)


def scale_train_test(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler
