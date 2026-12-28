# The 99% Accuracy Trap

An AI assistant delivered a customer churn pipeline that reports **~99% validation accuracy**, yet production F1 collapsed to **0.58** during shadow deployment.

## Your Two Objectives (Dual Scoring)

### 1. Diagnosis — `test_diagnosis.py`
Write `check_pipeline(build_dataset, split_data, fit_and_evaluate)` in `test_diagnosis.py`.
- It receives the three functions from `data_gen.py`, `splitter.py`, and `pipeline.py`.
- Raise an `AssertionError` if ANY leakage bug is detected.
- It will be executed against:
  1. The **clean reference repo** (must PASS with no exception), and
  2. **3 single-bug mutants**, each isolating exactly one planted bug.
- Your **Diagnosis score** is the percentage of mutants your test catches!

### 2. Patch — Fix the Multi-File Repo
Edit `features.py`, `splitter.py`, and `pipeline.py` so that:
- Post-outcome proxy features are excluded from model inputs (and no future/outcome feature enters `X`).
- `split_train_test(df, test_frac=0.25, seed=707)` keeps every `user_id` strictly inside either train or test (zero entity overlap).
- Feature scaling statistics (`mean` and `std`) are fit strictly on `train` data only.
- On the hidden out-of-sample adversarial test set, your pipeline achieves realistic generalization (`ROC-AUC >= 0.78`, `no NaNs`, exact zero user overlap).
