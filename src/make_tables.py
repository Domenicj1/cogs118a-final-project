"""Write the report's LaTeX tables from results/runs.csv, so no number is typed by hand.

Run from anywhere:  python src/make_tables.py   (writes report/tables/*.tex)
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "tables"

CLASSIFIERS = ["xgb", "svm", "rf", "mlp", "knn"]  # ordered by mean rank
NAMES = {
    "rf": "RF",
    "xgb": "XGBoost",
    "svm": "SVM (RBF)",
    "knn": "$k$-NN",
    "mlp": "MLP",
}
DATASETS = ["adult", "qsar", "hiv", "eeg"]
DNAMES = {"adult": "Adult", "qsar": "QSAR", "hiv": "HIV-1", "eeg": "EEG"}
PARTS = [0.2, 0.5, 0.8]
PLABEL = {0.2: "20/80", 0.5: "50/50", 0.8: "80/20"}


def test_accuracy_table(runs):
    """Mean (SD) test accuracy for every dataset x split; best per row in bold."""
    g = runs.groupby(["dataset", "train_frac", "classifier"])["test_acc"]
    mean, sd = g.mean().unstack(), g.std().unstack()
    lines = [
        r"\begin{tabular}{ll" + "c" * len(CLASSIFIERS) + "c}",
        r"\toprule",
        "Dataset & Split & "
        + " & ".join(NAMES[c] for c in CLASSIFIERS)
        + r" & Baseline \\",
        r"\midrule",
    ]
    for d in DATASETS:
        for i, p in enumerate(PARTS):
            m, s = mean.loc[(d, p)], sd.loc[(d, p)]
            best = m.max()
            cells = []
            for c in CLASSIFIERS:
                txt = f"{m[c]:.3f} ({s[c]:.3f})"
                cells.append(rf"\textbf{{{txt}}}" if m[c] == best else txt)
            base = runs.query("dataset == @d and train_frac == @p")[
                "majority_baseline"
            ].mean()
            name = DNAMES[d] if i == 0 else ""
            lines.append(
                f"{name} & {PLABEL[p]} & " + " & ".join(cells) + f" & {base:.3f} \\\\"
            )
        if d != DATASETS[-1]:
            lines.append(r"\midrule")
    # mean rank row (rank 1 = best test accuracy within each dataset x split)
    rank = mean.rank(axis=1, ascending=False, method="min").mean()
    lines += [
        r"\midrule",
        r"\multicolumn{2}{l}{Mean rank} & "
        + " & ".join(f"{rank[c]:.2f}" for c in CLASSIFIERS)
        + r" & -- \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT / "test_accuracy.tex").write_text("\n".join(lines) + "\n")


def train_val_test_table(runs):
    """Train / validation / test accuracy at the 80/20 split (3-trial means)."""
    sub = runs[runs.train_frac == 0.8]
    g = sub.groupby(["dataset", "classifier"])[["train_acc", "val_acc", "test_acc"]]
    m = g.mean()
    lines = [
        r"\begin{tabular}{l" + "ccc" * len(DATASETS) + "}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DNAMES[d]}}}" for d in DATASETS)
        + r" \\",
        "".join(
            rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(DATASETS))
        ),
        "Classifier & " + " & ".join(["Train & Val & Test"] * len(DATASETS)) + r" \\",
        r"\midrule",
    ]
    for c in CLASSIFIERS:
        cells = []
        for d in DATASETS:
            r = m.loc[(d, c)]
            cells += [f"{r.train_acc:.3f}", f"{r.val_acc:.3f}", f"{r.test_acc:.3f}"]
        lines.append(NAMES[c] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "train_val_test.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    test_accuracy_table(runs)
    train_val_test_table(runs)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.tex'))} to {OUT}")


if __name__ == "__main__":
    main()
