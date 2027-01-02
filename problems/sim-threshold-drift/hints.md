# Hints

1. **Static threshold in `prior.py`**: Under label shift with calibrated training probabilities, compare `log_odds_deploy = log_odds_train + logit(deploy_prior) - logit(train_prior)`. Solving for the cutoff on the raw training score gives `logit(t_adj) = logit(t_base) + logit(train_prior) - logit(deploy_prior)`.
2. **Crash on zero positives in `metrics.py`**: Check every denominator in `precision_recall_f1`—`tp + fp`, `tp + fn`, and `precision + recall`.
3. **Training-set tuning in `selector.py`**: Which arrays are passed to `precision_recall_f1` inside the candidate loop?
