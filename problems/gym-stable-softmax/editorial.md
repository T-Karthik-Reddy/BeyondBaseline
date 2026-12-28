# Editorial: Why Log-Sum-Exp Matters

A naive `np.exp(x) / np.sum(np.exp(x))` overflows IEEE 754 `float64` at roughly `x > 709.78` and produces `inf / inf = nan`.

By shifting each row by its maximum:
```text
m = max_j(z_j)
log Σ exp(z_j) = m + log Σ exp(z_j - m)
```
every exponent is guaranteed to be `<= 0`, so `exp(z_j - m)` lies in `(0, 1]` and the largest term is always `exp(0) = 1`, preventing both overflow and underflow-to-zero in the denominator.

For cross-entropy loss, computing `log_softmax` directly avoids forming near-zero probabilities before taking `np.log`, keeping gradients exact even at logits like `[1000, 0, -1000]`.

The combined gradient simplifies cleanly to:
```text
∂L / ∂z_{i,c} = (p_{i,c} - 1[c == y_i]) / N
```
