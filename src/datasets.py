"""
I wrote this python script to turn data/raw/*.csv into model-only arrays: X (float) and y in {-1,+1}.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MAX_ROWS = 10_000  # cap so SVM/MLP grid finish (Caruana paper used 5,000 train cases)


def _to_pm1(mask) -> np.ndarray:
    """Boolean 'is positive' -> labels in {-1,+1}"""
    return np.where(mask, 1, -1)


def load_qsar():
    df = pd.read_csv(RAW_DIR / "qsar_oral_toxicity.csv")
    X = df.drop(columns="target").to_numpy(dtype=float)
    y = _to_pm1(df["target"] == "positive")
    return X, y


def load_eeg():
    df = pd.read_csv(RAW_DIR / "eeg_eye_state.csv")
    X = df.drop(columns="target").to_numpy(dtype=float)
    y = _to_pm1(df["target"] == 1)
    return X, y


def load_hiv():
    df = pd.read_csv(RAW_DIR / "hiv1_protease.csv")
    X = pd.get_dummies(
        df, columns=["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"], dtype=int
    )
    X = X.drop(columns="target").to_numpy(dtype=float)
    y = _to_pm1(df["target"] == 1)
    return X, y


def load_adult():
    df = pd.read_csv(RAW_DIR / "adult.csv")
    clean_df = df.dropna()
    X = clean_df.drop(columns="target")
    X = pd.get_dummies(X)
    X = X.to_numpy(dtype=float)
    y = _to_pm1(clean_df["target"] == ">50K")
    return X, y


LOADERS = {
    "adult": load_adult,
    "qsar": load_qsar,
    "hiv": load_hiv,
    "eeg": load_eeg,
}


def load_dataset(name: str, seed: int = 0):
    X, y = LOADERS[name]()
    if len(y) > MAX_ROWS:
        idx = np.random.default_rng(seed).choice(len(y), MAX_ROWS, replace=False)
        X, y = X[idx], y[idx]
    return X, y


if __name__ == "__main__":
    for name in LOADERS:
        X, y = load_dataset(name)
        print(f"{name:6s} X={X.shape} positive rate ={np.mean(y == 1):.3f}")
