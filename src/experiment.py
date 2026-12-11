"""Run the Caruana-style benchmark: every classifier x dataset x partition x trial.

For each (dataset, classifier, train fraction, trial):
  1. split the data into train/test (stratified, seeded by the trial number)
  2. pick hyperparameters with k-fold cross-validation on the TRAIN split only
  3. refit the best setting on the whole train split, score train and test accuracy
  4. append one row to results/runs.csv and save the full CV grid for heatmaps

Run from anywhere:
    python src/experiment.py --quick          # tiny smoke test (about a minute)
    python src/experiment.py                  # the full run
    python src/experiment.py --datasets hiv eeg --classifiers knn rf

Finished runs are skipped, so you can stop it (Ctrl-C) and start it again.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from datasets import LOADERS, load_dataset

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
CV_DIR = RESULTS_DIR / "cv"

TRAIN_FRACTIONS = [0.2, 0.5, 0.8]  # the assignment's 20/80, 50/50, 80/20 partitions
N_TRIALS = 3
CV_FOLDS = 5


def make_classifiers():
    """name -> (estimator, hyperparameter grid).

    Models that use distances or gradients (SVM, k-NN, MLP) get a StandardScaler
    inside a Pipeline. GridSearchCV refits the whole pipeline on each CV fold, so
    the scaler only ever sees training-fold data: no test statistics leak in.
    Tree models (RF, XGBoost) split on thresholds, so scaling changes nothing.
    """
    return {
        "rf": (
            RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=0),
            # paper: 1024 trees, feature-subset size varied; this is the key RF knob
            {"max_features": ["sqrt", "log2", 0.2, 0.5]},
        ),
        "xgb": (
            XGBClassifier(n_jobs=1, random_state=0, eval_metric="logloss"),
            {
                "n_estimators": [100, 300],
                "max_depth": [3, 6],
                "learning_rate": [0.05, 0.3],
            },
        ),
        "svm": (
            Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf"))]),
            {
                "clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.001, 0.01, 0.1],
            },
        ),
        "knn": (
            Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {
                "clf__n_neighbors": [1, 3, 5, 9, 15, 25, 51],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "mlp": (
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            max_iter=300, early_stopping=True, random_state=0
                        ),
                    ),
                ]
            ),
            {
                # the assignment notes MLPs may need ~3 layers on some datasets
                "clf__hidden_layer_sizes": [(64,), (128, 64), (128, 128, 64)],
                "clf__alpha": [1e-4, 1e-2],
            },
        ),
    }


QUICK_GRIDS = {  # one or two settings each, for a fast end-to-end check
    "rf": {"max_features": ["sqrt"]},
    "xgb": {"n_estimators": [50], "max_depth": [3], "learning_rate": [0.3]},
    "svm": {"clf__C": [1, 10], "clf__gamma": ["scale"]},
    "knn": {"clf__n_neighbors": [5, 15], "clf__weights": ["uniform"]},
    "mlp": {"clf__hidden_layer_sizes": [(64,)], "clf__alpha": [1e-4]},
}


def already_done():
    """Set of (dataset, classifier, train_frac, trial) keys already in runs.csv."""
    if not RUNS_CSV.exists():
        return set()
    df = pd.read_csv(RUNS_CSV)
    return set(zip(df.dataset, df.classifier, df.train_frac, df.trial, strict=True))


def run_one(X, y, dataset, clf_name, estimator, grid, train_frac, trial, cv_folds):
    # 1. Split. stratify keeps the class balance the same in train and test
    #    (matters for QSAR's 8% positives). random_state=trial makes each of the
    #    3 trials a different, but reproducible, random split.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=train_frac, stratify=y, random_state=trial
    )

    # 2. Cross-validate every grid setting on the TRAIN split only.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=trial)
    search = GridSearchCV(
        estimator,
        grid,
        cv=cv,
        scoring="accuracy",
        return_train_score=True,  # lets us plot train vs validation curves
        n_jobs=-1,  # use every CPU core, one grid setting per core
        refit=True,  # 3. refit the best setting on the whole train split
    )
    t0 = time.time()
    search.fit(X_tr, y_tr)
    seconds = time.time() - t0

    best = search.best_estimator_
    i = search.best_index_
    row = {
        "dataset": dataset,
        "classifier": clf_name,
        "train_frac": train_frac,
        "trial": trial,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "best_params": json.dumps(search.best_params_, default=str),
        "cv_train_acc": search.cv_results_["mean_train_score"][i],
        "val_acc": search.best_score_,  # mean CV accuracy of the chosen setting
        "train_acc": best.score(X_tr, y_tr),  # refit model on the full train split
        "test_acc": best.score(X_te, y_te),
        "majority_baseline": max(np.mean(y_te), 1 - np.mean(y_te)),
        "fit_seconds": round(seconds, 1),
    }

    # Save the whole grid so we can draw hyperparameter heatmaps later.
    CV_DIR.mkdir(parents=True, exist_ok=True)
    cv_table = pd.DataFrame(search.cv_results_)
    keep = [c for c in cv_table if c.startswith("param_")] + [
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
    ]
    cv_table[keep].to_csv(
        CV_DIR / f"{dataset}_{clf_name}_{train_frac}_{trial}.csv", index=False
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(LOADERS))
    parser.add_argument("--classifiers", nargs="+", default=list(make_classifiers()))
    parser.add_argument("--quick", action="store_true", help="tiny grids, 1 trial")
    args = parser.parse_args()

    global RUNS_CSV, CV_DIR
    if args.quick:  # keep smoke-test output separate from real results
        RUNS_CSV = RESULTS_DIR / "runs_quick.csv"
        CV_DIR = RESULTS_DIR / "cv_quick"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    classifiers = make_classifiers()
    n_trials = 1 if args.quick else N_TRIALS
    cv_folds = 3 if args.quick else CV_FOLDS
    done = already_done()

    for dataset in args.datasets:
        X, y = load_dataset(dataset)
        # XGBoost insists on labels 0..k-1, so fit everything on 0/1 instead of
        # -1/+1. Accuracy is identical; only the label names change.
        y = (y == 1).astype(int)
        for clf_name in args.classifiers:
            estimator, grid = classifiers[clf_name]
            if args.quick:
                grid = QUICK_GRIDS[clf_name]
            for train_frac in TRAIN_FRACTIONS:
                for trial in range(n_trials):
                    key = (dataset, clf_name, train_frac, trial)
                    if key in done:
                        continue
                    row = run_one(
                        X,
                        y,
                        dataset,
                        clf_name,
                        estimator,
                        grid,
                        train_frac,
                        trial,
                        cv_folds,
                    )
                    # append one row at a time, so a crash never loses finished runs
                    pd.DataFrame([row]).to_csv(
                        RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False
                    )
                    print(
                        f"{dataset:5s} {clf_name:4s} train={train_frac:.0%} "
                        f"trial={trial}  val={row['val_acc']:.3f}  "
                        f"test={row['test_acc']:.3f}  ({row['fit_seconds']}s)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
