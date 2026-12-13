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
| Full benchmark run (180 tuned runs) | Me | Run on my laptop; results in `results/` |
| `src/make_figures.py`, `src/make_tables.py` | Claude | Generate every figure and table in the report from `results/` |
| `report/main.tex` skeleton, tables, captions, `references.bib` | Claude | Section structure and per-section notes. Claude added two references (Rögnvaldsson & You 2004; Wolpert 1996) after checking their details; I am checking each reference against its source |; see the log below |

## Session log

### 2026-12-09: scope and repository setup
- Claude suggested UCI datasets matching my interests, plus Adult as an anchor to the original paper. I chose QSAR oral toxicity, HIV-1 protease cleavage, EEG eye state and Adult, and the five classifiers.
- Claude suggested the repo structure and wrote the skeleton of `download_data.py`. I found the dataset IDs online, then ran and verified the downloads.

### 2026-12-10: downloading the data
- Two of the four datasets (QSAR oral toxicity, HIV-1 protease) are not available through the `ucimlrepo` Python API. I troubleshot the failures; Claude suggested downloading and parsing their zip files from the UCI repository directly.

### 2026-12-11: loaders, tests, CI and experiments
- I wrote `datasets.py` from Claude's skeleton. Claude reviewed it and found six bugs, which I fixed.
- Claude wrote `tests/test_datasets.py` and the ruff, pytest and GitHub Actions configuration. I added them, ran them, debugged running pytest from the wrong folder, and fixed a path bug in `download_data.py`.
- Claude wrote `experiment.py`; I reviewed it line by line and ran the full benchmark on my computer (1 h 6 min).
- Claude wrote `make_figures.py` and `make_tables.py`.

### 2026-12-12: report
- Claude created the NeurIPS LaTeX skeleton: section structure, notes listing what each section should cover, the dataset and hyperparameter tables, figure and table captions, and `references.bib`.
- **How the report was written:** for every section I wrote a rough draft. Claude then revised it in the file, with my approval: it fixed technical errors and LaTeX, and rewrote much of the wording into academic register while keeping my content and structure. I reviewed each revision with `git diff`, made my own changes, rebuilt the PDF and committed.
- **Sections drafted by me and revised by Claude:** abstract, §1 Introduction, §2 Data, §3.1 Classifiers, §3.2 Protocol, §4 Results, §5.1 EEG leakage, §5.2 class imbalance, the limitations list, §6 Conclusion and Bonus points.
- **Errors Claude caught in my drafts and checked against `results/`:** `max_features` is a fraction of the features, not of tree depth; early stopping was fixed, not tuned; the SVM's gain on EEG was 1.1 points, not 12; k-NN's perfect training accuracy came mostly from distance weighting, not k = 1; the MLP on Adult never fit its training data closely; my conclusion overclaimed that the QSAR models miss most toxic compounds, which accuracy alone cannot show.
- **Written by Claude:** §5.3 "Outliers and feature scaling", from its analysis of the EEG data (3 outlier samples; channel AF4's standard deviation is about 7,100 vs. an interquartile range of about 31), and the recall bound in §5.2 (an accuracy of 0.943 is compatible with recall as low as 0.30).
- **Figures:** Claude changed `make_figures.py` to draw each figure at the printed page width (5.5 in) in a 2×2 layout, so the text is legible in the PDF.
- The idea that random splits leak information on the time-ordered EEG data was first raised by Claude when proposing datasets; the results then supported it.

- **Use of AI tools section:** written by me, summarizing this file.

## How I verified AI-generated work
- Ran every script locally; the loader tests pass, and CI runs lint and tests on every push.
- Checked dataset sizes and class balances against the UCI dataset pages.
- Reviewed every AI edit with `git diff` before committing.
- Checked the report's numbers against `results/runs.csv` (the tables are generated from it, never typed by hand).
