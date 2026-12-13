![CI](https://github.com/Domenicj1/cogs118a-final-project/actions/workflows/ci.yml/badge.svg)

# An Empirical Comparison of Five Supervised Classifiers on Drug-Discovery, Protein-Sequence, EEG, and Census Benchmarks

My (Domenic Jernigan) final project for COGS 118A, Supervised Machine Learning Algorithms (Prof. Zhuowen Tu), UC San Diego, Fall 2026 quarter.

A small-scale replication of Caruana & Niculescu-Mizil (2006), *An Empirical Comparison of Supervised Learning Algorithms*, applied to datasets from drug discovery, protein biology and neurotechnology. **Read the report: [`report/final_report.pdf`](report/final_report.pdf).**

## Results at a glance

Five classifiers on four UCI datasets, with three train/test splits (20/80, 50/50, 80/20) and three trials each. Hyperparameters were chosen by 5-fold cross-validation: 180 tuned runs, 8,820 model fits.

| Classifier | Mean rank (1 = best) | Mean test accuracy |
|---|---|---|
| XGBoost | 2.25 | 0.908 |
| SVM (RBF kernel) | 2.42 | 0.905 |
| Random forest | 2.92 | 0.895 |
| MLP | 3.50 | 0.901 |
| k-NN | 3.92 | 0.892 |

- **No classifier wins everywhere:** XGBoost is best on Adult, random forest on QSAR and the SVM on HIV-1.
- **Data leakage in EEG:** k-NN with k = 1 ranks first on EEG eye state, because randomly splitting one time-ordered recording puts near-identical neighboring samples on both sides of the split.
- **Accuracy hides a lot under imbalance:** on QSAR oral toxicity (8% toxic), every classifier beats the always-"not toxic" baseline by at most 2.5 points.

![Rank of each classifier per dataset and split](figures/fig1_rank_table.png)

## Datasets

| Dataset | Domain | Samples used | Features | Positive class |
|---|---|---|---|---|
| [QSAR oral toxicity](https://archive.ics.uci.edu/dataset/508/qsar+oral+toxicity) | Drug discovery | 8,992 | 1,024 (fingerprint bits) | very toxic (8.2%) |
| [HIV-1 protease cleavage](https://archive.ics.uci.edu/dataset/330/hiv+1+protease+cleavage) | Protein biology | 5,830 | 160 (one-hot amino acids) | cleaved (17.0%) |
| [EEG eye state](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) | Neurotechnology | 10,000 of 14,980 | 14 (EEG channels) | eyes closed (44.8%) |
| [Adult](https://archive.ics.uci.edu/dataset/2/adult) | Census (anchor to the original study) | 10,000 of 47,621 | 108 | income > $50K (24.2%) |

The data are not stored in this repository; `src/download_data.py` downloads them from the UCI repository.

## Reproduce everything

Requires Python 3.14 (CI runs on 3.14) and, for the report, a LaTeX installation with `latexmk`.

```bash
git clone https://github.com/Domenicj1/cogs118a-final-project.git
cd cogs118a-final-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py      # fetch the four UCI datasets into data/raw/
                                 #   then explore them in notebooks/01_eda.ipynb
python -m pytest -q              # check that every loader meets its contract
python src/experiment.py         # full benchmark: 180 tuned runs (~66 min on a laptop)
                                 #   add --quick for a ~1 min smoke test
python src/make_figures.py       # figures/ from results/
python src/make_tables.py        # report/tables/ from results/

cd report && latexmk -pdf final_report.tex
```

`results/` already contains the outputs of the full run, so the figures, tables and report can be rebuilt without re-running the experiments. The experiment runner skips runs that are already in `results/runs.csv`, so it can be stopped and restarted.

## Repository layout

```
src/
  download_data.py   download the UCI datasets into data/raw/
  datasets.py        load each dataset as X (float matrix), y in {-1, +1}
  experiment.py      stratified splits, 5-fold CV grid search, refit, scoring
  make_figures.py    figures for the report
  make_tables.py     LaTeX tables for the report
notebooks/
  01_eda.ipynb       exploratory data analysis of all four datasets
tests/               loader tests (run in CI)
results/             runs.csv (one row per tuned run) and cv/ (every CV grid)
figures/             generated figures
report/              NeurIPS-style LaTeX source and final_report.pdf
AI_USE.md            what AI assistance was used, and for what
```

## AI use

This project was built with help from Claude (Anthropic), as the course allows with disclosure. [`AI_USE.md`](AI_USE.md) records which parts Claude wrote, which parts I wrote, and how I verified everything.
