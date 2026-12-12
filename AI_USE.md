# AI Use Disclosure

The COGS 118A final project guidelines allow AI coding assistants for the implementation, provided the report states which AI systems were used and to what extent. This file is the running record behind the report's **Use of AI tools** section.

- **AI system:** Claude (Anthropic), used through the Claude app as a pair-programming and writing-review partner.
- **How I worked with it:** I set up the repository and environment myself, wrote the code from skeletons, ran every script on my own machine, and reviewed and altered each AI-written file and edit before committing it. Claude scaffolded the experiment and reporting scripts, reviewed my code for bugs, and edited my report drafts for LaTex syntaxical accuracy and academic register.

## Summary by component

| Component | Who wrote it | Notes |
|---|---|---|
| Project scope (5 classifiers × 4 datasets) | Me | Claude helped brainstorm candidate UCI datasets in my target domains (drug discovery, protein biology, neurotech); I chose the final four and the classifiers |
| Repo setup: folders, venv, `.gitignore`, GitHub repo | Me | Followed Claude's advice |
| `src/download_data.py` | Me, from Claude's skeleton | I found the UCI dataset IDs and handled the Adult label clean-up. Claude suggested downloading the two datasets `ucimlrepo` does not serve as zip files |
| `src/datasets.py` (loaders) | Me, from Claude's skeleton | Claude wrote the QSAR loader as the example and reviewed my draft; I fixed the bugs it found (path, label alignment, sampling with replacement, one-hot order) |
| `tests/test_datasets.py` | Claude's design, added and run by me | Checks the loader contract for every dataset |
| `pyproject.toml` (ruff, pytest) and `.github/workflows/ci.yml` | set up by me | I created the files, pushed them, and fixed the path bug in `download_data.py` |
| `src/experiment.py` (CV grid-search runner, hyperparameter grids) | Me and Claude | I reviewed Claude's plan and implemented it line by line myself before committing; constantly referencing the Python docs myself |
| Full benchmark run (180 tuned runs) | Me | Run on my laptop; results in `results/` |
| `src/make_figures.py`, `src/make_tables.py` | Claude | Generate every figure and table in the report from `results/` |
| `report/main.tex` skeleton, tables, captions, `references.bib` | Claude | Section structure and per-section notes; I am checking each reference against its source |
| Report prose | Me, with Claude's edits | See the log below for which sections Claude edited or wrote |

## Session log

### 2026-12-09: scope and repository setup
- Claude suggested UCI datasets matching my interests, plus Adult as an anchor to the original paper. I chose QSAR oral toxicity, HIV-1 protease cleavage, EEG eye state and Adult, and the five classifiers.
- Claude suggested the repo structure and wrote the skeleton of `download_data.py`. I found the dataset IDs online, then ran and verified the downloads.

### 2026-12-10: downloading the data
- Two of the four datasets (QSAR oral toxicity, HIV-1 protease) are not available through the `ucimlrepo` Python API. I troubleshot the failures; Claude suggested downloading and parsing their zip files from the UCI repository directly.

### 2026-12-11: loaders, tests, CI and experiments
- I wrote `datasets.py` from Claude's skeleton. Claude reviewed it and found six bugs, which I fixed.
- I suggested `tests/test_datasets.py`, the ruff and pytest configuration, and the GitHub Actions workflow. I added them, ran them, and fixed a path bug in `download_data.py`.
- Claude drafted `experiment.py`; I reviewed and implemented it and ran the full benchmark on my computer.
- Claude wrote `make_figures.py` and `make_tables.py`.

### 2026-12-12: report
- Claude created the NeurIPS LaTeX skeleton: section structure, notes listing what each section should cover, the dataset and hyperparameter tables, figure and table captions, and `references.bib`.
- **§3.1 Classifiers:** I drafted the random forest, XGBoost, SVM, k-NN, MLP and feature-scaling paragraphs. Claude edited them, with my approval, to help catch small technical errors.
- **§5.3 Limitations, "Outliers and feature scaling":** written by Claude from its analysis of the EEG data (3 outlier samples; channel AF4's standard deviation is about 7,100 vs. an interquartile range of about 31).
- The idea that random splits leak information on the time-ordered EEG data was first raised by Claude when proposing datasets; the results then supported it.

<!-- Add an entry for each further report section: what I wrote, and what Claude edited or wrote. -->

## How I verified AI-generated work
- Ran every script locally; the loader tests pass, and CI runs lint and tests on every push.
- Checked dataset sizes and class balances against the UCI dataset pages.
- Reviewed every AI edit with `git diff` before committing.
- Checked the report's numbers against `results/runs.csv` (the tables are generated from it, never typed by hand).
