# Editorial: Logit-Space Binary Cross-Entropy

For label `y ∈ {0, 1}` and logit `z`:
```text
-[y · log σ(z) + (1 - y) · log(1 - σ(z))] = max(z, 0) - z·y + log(1 + exp(-|z|))
```
Using `np.log1p(np.exp(-np.abs(z)))` guarantees precision near zero and never overflows because `-|z| <= 0`.

With L2 regularization applied only to weights `w`:
```text
∇_w L = (1 / N) · Xᵀ(σ(z) - y) + (λ / N) · w
```
