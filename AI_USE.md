# AI Use Disclosure

The COGS 118A final project guidelines allow AI coding assistants for the implementation, provided the report states which AI systems were used and to what extent. This file is the running record behind the report's **Use of AI tools** section.

- **AI system:** Claude (Anthropic), used through the Claude app as a pair-programming and writing-review partner.
- **How I worked with it:** I set up the repository and environment myself, wrote the code from skeletons, ran every script on my own machine, and reviewed and altered each AI-written file and edit before committing it. Claude wrote the experiment and reporting scripts, reviewed my code for bugs, and revised my report drafts for technical accuracy, LaTeX and academic register.

## Summary by component

| Component | Who wrote it | Notes |
|---|---|---|
| Project scope (5 classifiers × 4 datasets) | Me | Claude helped brainstorm candidate UCI datasets in my target domains (drug discovery, protein biology, neurotech); I chose the final four and the classifiers |
| Repo setup: folders, venv, `.gitignore`, GitHub repo | Me | Followed Claude's advice |
| `src/download_data.py` | Me, from Claude's skeleton | I found the UCI dataset IDs and handled the Adult label clean-up. Claude suggested downloading the two datasets `ucimlrepo` does not serve as zip files |
| `src/datasets.py` (loaders) | Me, from Claude's skeleton | Claude wrote the QSAR loader as the example and reviewed my draft; I fixed the bugs it found (path, label alignment, sampling with replacement, one-hot order) |
| `tests/test_datasets.py` | Claude's design, added and run by me | Checks the loader contract for every dataset |
| `pyproject.toml` (ruff, pytest) and `.github/workflows/ci.yml` | Claude's configuration, set up by me | I created the files, pushed them, and fixed the path bug in `download_data.py` |
| `src/experiment.py` (CV grid-search runner, hyperparameter grids) | Me, from Claude's skeleton | I reviewed it line by line against the Python and scikit-learn docs before committing, and ran it |
| `notebooks/01_eda.ipynb` (exploratory data analysis) | Claude, at my request | Written after the report, for my learning; it measures the EEG leakage directly (random vs. time-blocked splits) |
| Full benchmark run (180 tuned runs) | Me | Run on my laptop; results in `results/` |
| `src/make_figures.py`, `src/make_tables.py` | Claude | Generate every figure and table in the report from `results/` |
| `report/main.tex` skeleton, tables, captions, `references.bib` | Claude | Section structure and per-section notes. Claude added two references (Rögnvaldsson & You 2004; Wolpert 1996) after checking their details; I checked each reference against its source | |

- **Use of AI tools section:** written by me, summarizing this file.

## How I verified AI-generated work
- Ran every script locally; the loader tests pass, and CI runs lint and tests on every push.
- Checked dataset sizes and class balances against the UCI dataset pages.
- Reviewed every AI edit with `git diff` before committing.
- Checked the report's numbers against `results/runs.csv` (the tables are generated from it, never typed by hand).
