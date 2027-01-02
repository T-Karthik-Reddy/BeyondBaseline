# The Base-Rate Mirage

A binary classification decisioning pipeline looks solid in a balanced lab benchmark, then misbehaves under deployment shifts:

- The chosen decision threshold overfits the training split instead of tracking holdout validation performance.
- Conservative candidate thresholds that predict zero positives crash metric evaluation with `ZeroDivisionError`.
- When the real-world positive base rate changes from the training prior, the pipeline keeps applying the static training threshold.

## Your Repository

- `prior.py` — `adjust_threshold_for_prior(base_threshold, train_prior, deploy_prior)` adjusts the cutoff for label shift.
- `metrics.py` — `precision_recall_f1(y_true, y_pred)` computes binary precision, recall, and F1.
- `selector.py` — `select_best_threshold(train_scores, train_labels, val_scores, val_labels, candidates)` selects the F1-optimal cutoff.
- `threshold.py` — orchestrates selection, prior adjustment, and validation reporting.
- `test_diagnosis.py` — currently runs a smoke test where train equals val, priors are both `0.5`, and positives are predicted.

## Your Task

1. Identify the **three real bugs** (and ignore the two distractors in `diagnosis_items`).
2. Add assertions to `run_diagnosis()` in `test_diagnosis.py` that pass on the fixed repo and fail on each single-bug mutant.
3. Patch `prior.py`, `metrics.py`, and `selector.py` so prior shift uses Bayes log-odds adjustment, zero denominators safely return `0.0`, and threshold tuning runs exclusively on the holdout validation slice.
