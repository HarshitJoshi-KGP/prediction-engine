"""Data helpers: a synthetic stand-in for an AQI dataset, a CSV loader, and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["temp", "humidity", "wind", "no2", "co", "so2", "pm25", "voc"]


def make_synthetic_aqi(n: int = 5000, n_regimes: int = 5, noise: float = 2.5, seed: int = 0) -> pd.DataFrame:
    """Synthetic O3 data with several chemistry 'regimes'.

    The regime is a (hidden) function of the features, so a gate can learn it,
    and every regime has its own linear response. A single linear model is
    therefore a poor fit by construction. THIS IS NOT REAL AQI DATA: numbers
    obtained on it say nothing about your real dataset.
    """
    rng = np.random.default_rng(seed)
    d = len(FEATURES)
    X = rng.normal(size=(n, d))
    X[:, 4] += 0.4 * X[:, 3]  # mild correlation between NO2 and CO
    gate = rng.normal(size=(n_regimes, d))
    z = np.argmax(X @ gate.T, axis=1)
    W = rng.normal(scale=5.0, size=(n_regimes, d))
    b = rng.normal(scale=10.0, size=n_regimes) + 40.0
    y = b[z] + np.sum(X * W[z], axis=1) + rng.normal(scale=noise, size=n)
    df = pd.DataFrame(X, columns=FEATURES)
    df["o3"] = np.clip(y, 0, None)
    df["true_regime"] = z
    return df


def load_csv(path: str, target: str = "o3", drop: tuple = ("true_regime",)):
    """Load a numeric CSV; returns (X, y, feature_names). Rows with NaNs are dropped."""
    df = pd.read_csv(path)
    if target not in df.columns:
        raise KeyError(f"target column '{target}' not found. Columns: {list(df.columns)}")
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df = df.select_dtypes(include=[np.number]).dropna()
    X = df.drop(columns=[target])
    return X.to_numpy(float), df[target].to_numpy(float), list(X.columns)


COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()


def prepare_beijing(raw: pd.DataFrame) -> pd.DataFrame:
    """UCI Beijing station file -> numeric features + 'o3', in time order.

    Every feature is measured in the same hour as the target, so this estimates O3
    from the other readings. It is not a forecast. Hour, month and wind direction are
    circular, so they become sin/cos pairs. Rows with any missing reading are dropped.
    """
    raw = raw.sort_values(["year", "month", "day", "hour"])
    df = pd.DataFrame(
        {
            name.lower().replace(".", ""): raw[name]
            for name in ["PM2.5", "PM10", "SO2", "NO2", "CO", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
        }
    )
    wind = raw["wd"].map({d: i / len(COMPASS) for i, d in enumerate(COMPASS)})
    for name, turn in {"hour": raw["hour"] / 24, "month": (raw["month"] - 1) / 12, "wind": wind}.items():
        df[f"{name}_sin"] = np.sin(2 * np.pi * turn)
        df[f"{name}_cos"] = np.cos(2 * np.pi * turn)
    df["o3"] = raw["O3"]
    return df.dropna().reset_index(drop=True)


def time_split(X, y, val: float = 0.2, test: float = 0.2):
    """Oldest rows train, newest rows test. Use for time series: neighbouring hours are
    nearly identical, so a random split leaks test rows into training."""
    n = len(y)
    a, b = n - int(n * val) - int(n * test), n - int(n * test)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def train_val_test_split(X, y, seed: int = 0, val: float = 0.2, test: float = 0.2):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test, n_val = int(len(y) * test), int(len(y) * val)
    te, va, tr = idx[:n_test], idx[n_test : n_test + n_val], idx[n_test + n_val :]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])
