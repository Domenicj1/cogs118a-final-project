"""
Script to download my project's UCI datasets into data/raw/ as CSVs.
Run from the repo root: python src/download_data.py

Each CSV has feature columns plus a final "target" column.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve.parent.parent
RAW_DIR = ROOT / "data" / "raw"


def fetch_zip(url: str) -> zipfile.ZipFile:
    with urllib.request.urlopen(url) as resp:
        return zipfile.ZipFile(io.BytesIO(resp.read()))


def load_adult() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=2)
    df = dataset.data.features.copy()
    # the test split's labels end in "." (">50K."), so strip it to get 2 classes
    df["target"] = dataset.data.targets.iloc[:, 0].str.rstrip(".")
    return df


def load_eeg_eye_state() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=264)
    df = dataset.data.features.copy()
    df["target"] = dataset.data.targets.iloc[:, 0]
    return df


def load_qsar_oral_toxicity() -> pd.DataFrame:
    # Not available via ucimlrepo: one headerless ";"-separated file,
    # 1024 binary fingerprint bits followed by a positive/negative label.
    z = fetch_zip(
        "https://archive.ics.uci.edu/static/public/508/qsar+oral+toxicity.zip"
    )
    df = pd.read_csv(z.open("qsar_oral_toxicity.csv"), sep=";", header=None)
    df.columns = [f"bit_{i}" for i in range(df.shape[1] - 1)] + ["target"]
    return df


def load_hiv1_protease() -> pd.DataFrame:
    # Not available via ucimlrepo: four overlapping "octamer,label" files
    # (746, 1625, Schilling, Impens). We pool them, drop duplicate octamers,
    # and drop octamers whose label differs across files.
    z = fetch_zip(
        "https://archive.ics.uci.edu/static/public/330/hiv+1+protease+cleavage.zip"
    )
    files = ["746Data.txt", "1625Data.txt", "schillingData.txt", "impensData.txt"]
    df = pd.concat(
        pd.read_csv(z.open(f), header=None, names=["seq", "target"]) for f in files
    )
    n_labels = df.groupby("seq")["target"].nunique()
    df = df[~df["seq"].isin(n_labels[n_labels > 1].index)]
    df = df.drop_duplicates("seq").reset_index(drop=True)
    # one categorical column per amino-acid position (p1..p8)
    positions = pd.DataFrame(
        df["seq"].map(list).tolist(), columns=[f"p{i}" for i in range(1, 9)]
    )
    return pd.concat([positions, df["target"]], axis=1)


DATASETS = {
    "adult": load_adult,
    "qsar_oral_toxicity": load_qsar_oral_toxicity,
    "hiv1_protease": load_hiv1_protease,
    "eeg_eye_state": load_eeg_eye_state,
}


def download(name: str, loader) -> None:
    out = RAW_DIR / f"{name}.csv"
    if out.exists():
        print(f"skip {name} (already have {out})")
        return
    df = loader()
    df.to_csv(out, index=False)
    print(f"saved {name}: {df.shape} -> {out}")
    print(df["target"].value_counts(), "\n")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, loader in DATASETS.items():
        download(name, loader)
