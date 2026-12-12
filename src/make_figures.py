"""Turn results/runs.csv and results/cv/*.csv into the report's figures and tables.

Run from anywhere:  python src/make_figures.py
Writes PNGs to figures/ and summary CSVs to results/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

# Fixed order and colors: a classifier keeps its color in every figure.
CLASSIFIERS = ["rf", "xgb", "svm", "knn", "mlp"]
NAMES = {
    "rf": "Random forest",
    "xgb": "XGBoost",
    "svm": "SVM (RBF)",
    "knn": "k-NN",
    "mlp": "MLP",
}
COLORS = {  # validated categorical palette (colorblind-safe adjacent pairs)
    "rf": "#257de0",
    "xgb": "#f47230",
    "svm": "#00b894",
    "knn": "#f2a600",
    "mlp": "#ee7fac",
}
MARKERS = {"rf": "o", "xgb": "s", "svm": "^", "knn": "D", "mlp": "v"}  # not color alone
DATASETS = ["adult", "qsar", "hiv", "eeg"]
DNAMES = {
    "adult": "Adult (census income)",
    "qsar": "QSAR oral toxicity",
    "hiv": "HIV-1 protease cleavage",
    "eeg": "EEG eye state",
}
PARTS = [0.2, 0.5, 0.8]
PART_LABELS = ["20/80", "50/50", "80/20"]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def summary_tables(runs):
    """Mean +/- SD over the 3 trials, plus per-setting ranks (1 = best test acc)."""
    g = runs.groupby(["dataset", "classifier", "train_frac"])
    # rank on unrounded means so near-ties are broken the same way as in the tables
    summ = g[["train_acc", "val_acc", "test_acc"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ["rank"] = summ.groupby(["dataset", "train_frac"])["test_acc_mean"].rank(
        ascending=False, method="min"
    )
    summ.round(4).to_csv(RESULTS / "summary_by_partition.csv", index=False)

    mean_rank = summ.groupby("classifier")["rank"].mean().reindex(CLASSIFIERS)
    overall = summ.groupby("classifier")["test_acc_mean"].mean().reindex(CLASSIFIERS)
    table = pd.DataFrame({"mean_rank": mean_rank, "mean_test_acc": overall.round(4)})
    table.sort_values("mean_rank").to_csv(RESULTS / "summary_ranks.csv")
    return summ, table.sort_values("mean_rank")


def fig_rank_heatmap(summ, order):
    """Paper-style rank table: rows = dataset x partition, columns = classifiers."""
    rows = [(d, p) for d in DATASETS for p in PARTS]
    rank = np.array(
        [
            [
                summ.query("dataset==@d and train_frac==@p and classifier==@c")[
                    "rank"
                ].item()
                for c in order
            ]
            for d, p in rows
        ]
    )
    acc = np.array(
        [
            [
                summ.query("dataset==@d and train_frac==@p and classifier==@c")[
                    "test_acc_mean"
                ].item()
                for c in order
            ]
            for d, p in rows
        ]
    )
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    # rank 1 = darkest blue; one hue, light -> dark (sequential)
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#1757ac", "#338ced", "#84b9f3", "#b6d5f8", "#e3effc"]
    )
    ax.imshow(rank, cmap=cmap, vmin=0.5, vmax=5.5, aspect="auto")
    for i in range(rank.shape[0]):
        for j in range(rank.shape[1]):
            dark_cell = rank[i, j] <= 2
            ax.text(
                j,
                i,
                f"{acc[i, j]:.3f}\n#{int(rank[i, j])}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if dark_cell else INK,
            )
    ax.set_xticks(range(len(order)), [NAMES[c] for c in order])
    ax.set_yticks(
        range(len(rows)),
        [f"{DNAMES[d].split(' (')[0]}  {PART_LABELS[PARTS.index(p)]}" for d, p in rows],
    )
    for k in range(1, len(DATASETS)):  # separate datasets
        ax.axhline(k * 3 - 0.5, color="white", linewidth=3)
    ax.grid(False)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title(
        "Test accuracy and rank per dataset and train/test split\n"
        "(mean of 3 trials; #1 = best; columns ordered by mean rank)",
        fontsize=9,
        pad=28,
    )
    fig.savefig(FIGS / "fig1_rank_table.png")
    plt.close(fig)


def fig_learning_curves(runs):
    """Test accuracy vs training fraction: does more data help?"""
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2))
    for ax, d in zip(axes.flat, DATASETS, strict=True):
        sub = runs[runs.dataset == d]
        for c in CLASSIFIERS:
            s = sub[sub.classifier == c].groupby("train_frac")["test_acc"]
            ax.errorbar(
                PARTS,
                s.mean(),
                yerr=s.std(),
                color=COLORS[c],
                marker=MARKERS[c],
                markersize=6,
                linewidth=2,
                capsize=2,
                label=NAMES[c],
            )
        base = sub["majority_baseline"].mean()
        ax.set_title(DNAMES[d], loc="left", pad=14)
        ax.set_xticks(PARTS, [f"{int(p * 100)}%" for p in PARTS])
        ax.set_xlabel("Share of data used for training")
        ax.set_ylabel("Test accuracy")
        ax.text(  # under the title, so it never collides with the data
            0,
            1.01,
            f"majority-class baseline = {base:.3f}",
            transform=ax.transAxes,
            va="bottom",
            fontsize=7.5,
            color=MUTED,
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_learning_curves.png")
    plt.close(fig)


def fig_train_vs_test(summ):
    """Train vs test accuracy at the 80/20 split: how much each model overfits."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), sharey=False)
    s80 = summ[summ.train_frac == 0.8]
    for ax, d in zip(axes, DATASETS, strict=True):
        sub = s80[s80.dataset == d].set_index("classifier").reindex(CLASSIFIERS)
        y = np.arange(len(CLASSIFIERS))
        ax.hlines(y, sub.test_acc_mean, sub.train_acc_mean, color=GRID, linewidth=3)
        ax.scatter(sub.train_acc_mean, y, color=MUTED, s=30, label="Train", zorder=3)
        ax.scatter(
            sub.test_acc_mean,
            y,
            c=[COLORS[c] for c in CLASSIFIERS],
            s=45,
            marker="o",
            edgecolor="white",
            linewidth=1,
            label="Test",
            zorder=4,
        )
        ax.set_yticks(y, [NAMES[c] for c in CLASSIFIERS] if d == "adult" else [])
        ax.invert_yaxis()
        ax.set_title(DNAMES[d].split(" (")[0], loc="left")
        ax.set_xlabel("Accuracy")
    fig.suptitle("Train (gray) vs test (color) accuracy, 80/20 split", y=1.04)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_train_vs_test.png")
    plt.close(fig)


def load_cv(dataset, clf, frac=0.8):
    """Average the saved CV grids over the 3 trials for one dataset/classifier."""
    parts = [
        pd.read_csv(RESULTS / "cv" / f"{dataset}_{clf}_{frac}_{t}.csv")
        for t in range(3)
    ]
    df = pd.concat(parts)
    params = [c for c in df if c.startswith("param_")]
    return df.groupby(params, as_index=False)[
        ["mean_train_score", "mean_test_score"]
    ].mean()


def fig_svm_heatmaps():
    """SVM validation accuracy over the C x gamma grid (80/20 split, 3-trial mean)."""
    gammas = ["0.001", "0.01", "0.1", "scale"]
    Cs = [0.1, 1, 10, 100]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, d in zip(axes, DATASETS, strict=True):
        cv = load_cv(d, "svm")
        cv["g"] = cv["param_clf__gamma"].astype(str)
        grid = cv.pivot_table(
            index="param_clf__C", columns="g", values="mean_test_score"
        )
        grid = grid.reindex(index=Cs, columns=gammas)
        im = ax.imshow(grid.values, cmap="Blues", aspect="auto", origin="lower")
        lo, hi = np.nanmin(grid.values), np.nanmax(grid.values)
        bi, bj = np.unravel_index(np.nanargmax(grid.values), grid.shape)
        for i in range(len(Cs)):
            for j in range(len(gammas)):
                v = grid.values[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.3f}" + ("*" if (i, j) == (bi, bj) else ""),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v > lo + 0.55 * (hi - lo) else INK,
                )
        ax.set_xticks(range(len(gammas)), gammas)
        ax.set_yticks(range(len(Cs)), [str(c) for c in Cs])
        ax.set_xlabel("gamma")
        ax.set_ylabel("C" if d == "adult" else "")
        ax.set_title(DNAMES[d].split(" (")[0], loc="left")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "SVM (RBF): mean 5-fold validation accuracy per (C, gamma); * = best", y=1.05
    )
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_svm_heatmaps.png")
    plt.close(fig)


def fig_knn_curves():
    """k-NN train vs validation accuracy as k grows (uniform weights, 80/20)."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, d in zip(axes, DATASETS, strict=True):
        cv = load_cv(d, "knn")
        cv = cv[cv.param_clf__weights == "uniform"].sort_values(
            "param_clf__n_neighbors"
        )
        k = cv.param_clf__n_neighbors
        ax.plot(
            k,
            cv.mean_train_score,
            color=MUTED,
            marker="o",
            markersize=4,
            linewidth=2,
            label="Train",
        )
        ax.plot(
            k,
            cv.mean_test_score,
            color=COLORS["knn"],
            marker="D",
            markersize=5,
            linewidth=2,
            label="Validation",
        )
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 9, 25, 51], ["1", "3", "9", "25", "51"])
        ax.set_xlabel("k (neighbors, log scale)")
        ax.set_title(DNAMES[d].split(" (")[0], loc="left")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=7.5)
    fig.suptitle(
        "k-NN: train vs validation accuracy as k grows (uniform weights, 80/20 split)",
        y=1.05,
    )
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_knn_curves.png")
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    assert len(runs) == len(DATASETS) * len(CLASSIFIERS) * len(PARTS) * 3, len(runs)
    summ, ranks = summary_tables(runs)
    print(ranks.to_string())
    fig_rank_heatmap(summ, list(ranks.index))
    fig_learning_curves(runs)
    fig_train_vs_test(summ)
    fig_svm_heatmaps()
    fig_knn_curves()
    print(f"wrote {len(list(FIGS.glob('*.png')))} figures to {FIGS}")


if __name__ == "__main__":
    main()
