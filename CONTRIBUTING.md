# Contributing to BeyondBaseline

BeyondBaseline is a **zero-cost, local-first** ML engineering workbench. Every feature and problem must run in the learner's own browser (Pyodide WebAssembly), optional BYO-GitHub sync, or exported Google Colab / Kaggle notebooks — with no mandatory backend servers or paid APIs.

## Adding a Problem
Create a folder under `problems/<slug>/` matching `^[a-z0-9][a-z0-9-]*$` containing:
- `problem.yaml` (validated by `scripts/bundle-problems.mjs`; allowed packages: `numpy`, `pandas`, `scikit-learn`, `scipy`, `duckdb`)
- `statement.md` (clear contract, edge cases, no raw `$` LaTeX — use Unicode/backticks)
- `hints.md` (progressive `## Hint N` sections)
- `editorial.md` (**minimum 300 words** enforced by `scripts/check_editorials.py` — intuition/math, walkthrough, complexity, edge cases, production lessons)
- `workspace/` (starter code; for Simulators include `test_diagnosis.py` with `def run_diagnosis():`)
- `solutions/reference.py` (or `solutions/reference/`) + `solutions/alternative.py` (or `solutions/alternative/`)
- `grader/extract.py` and `grader/grade.py`
- For `simulator` problems: `mutants/` with single-bug overrides and `distractor: true` checklist items in `problem.yaml`

## Local Python Prerequisites
To run `scripts/check_problems.py` locally, install Python 3 with the core ML stack used by the problem graders:
```bash
pip install numpy pandas scikit-learn
```

## Required Checks Before Opening a PR
```bash
npm run test:services
python3 scripts/check_problems.py <your-slug>
python3 scripts/check_editorials.py
npm run build
```

All PRs targeting `main` must pass `Check Problems & Build`, `Editorial Quality Gate`, and `Playwright & Axe Smoke CI`.
