## Hint 1 — Conceptual
Subtracting a constant `c` from every entry in a row does not change softmax probabilities because `exp(z_i - c) / Σ exp(z_j - c) == exp(z_i) / Σ exp(z_j)`.

## Hint 2 — Diagnostic
For `log(softmax(z))`, computing `np.exp(z)` before taking `log` underflows small probabilities to `0.0`, producing `-inf`. Instead compute `shifted = z - max(z)`, then `log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))`.

## Hint 3 — Implementation
The gradient of mean cross-entropy w.r.t. logits simplifies to `(probs - one_hot_targets) / N`.
