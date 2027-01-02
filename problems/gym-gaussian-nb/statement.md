# Gaussian Naive Bayes (Log-Space)

Implement `gaussian_nb_predict(X_train, y_train, X_test, var_smoothing=1e-9)` returning `(preds, log_probs)`:
- Estimate per-class prior `P(c)`, mean `mu_c`, and variance `var_c + var_smoothing`.
- Compute unnormalized log-posterior for each class in log-space (avoid multiplying raw Gaussian densities, which underflow in high dimensions).
- Labels can be any integers. Return the labels themselves in `preds`, and one `log_probs` column per class in sorted label order.
- Return integer `preds` and float array `log_probs` normalized with log-sum-exp so `exp(log_probs).sum(axis=1) == 1`.
