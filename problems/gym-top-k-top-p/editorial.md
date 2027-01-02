# Editorial: Temperature, Top-K, and Exact Nucleus Truncation

## Why Sampling Filters Go Wrong

Decoder sampling combines three distinct transformations: temperature scaling, top-k truncation, and top-p (nucleus) filtering. Each looks simple in isolation, yet naive implementations routinely introduce subtle off-by-one bugs, probability drift, or division-by-zero failures on peaked distributions.

The most common failure is in nucleus filtering. If you write `keep = np.cumsum(p_sorted) <= top_p`, the single token whose mass pushes the cumulative sum past `top_p` is dropped. On a confident distribution where `p_1 = 0.95` and `top_p = 0.9`, that rule drops **every** token and leaves an all-zero vector that divides by zero during renormalization.

## Step-by-Step Solution Walkthrough

The reference `filter_distribution` executes the stages in strict order:

1. **Greedy edge case and temperature scaling:** When `temperature <= 0.0`, dividing by temperature would divide by zero or invert the ranking. Returning a one-hot vector at `np.argmax(x)` handles greedy decoding cleanly. For positive temperature, dividing logits by `float(temperature)` before `_stable_softmax` sharpens (`T < 1`) or flattens (`T > 1`) the distribution without overflowing `exp`.
2. **Top-K truncation:** Only applied when `0 < top_k < len(probs)`. Indices are sorted descending with `np.argsort(probs)[::-1]`, a boolean mask preserves `order[:top_k]`, surviving entries are zeroed outside the mask, and the vector is renormalized so subsequent top-p operates on the post-top-k distribution.
3. **Exact nucleus truncation:** Sorting descending again, the key expression shifts the cumulative sum right by one slot:

```text
cum_before = np.cumsum(sorted_p) - sorted_p
keep_sorted = cum_before < top_p
```

- For rank 0, `cum_before[0] = 0.0 < top_p`, so the top-1 token is always retained (explicitly reinforced by `keep_sorted[0] = True` against float noise).
- For the first token whose inclusion reaches or exceeds `top_p`, its *preceding* cumulative mass is still strictly less than `top_p`, so it is kept.
- Every token strictly after that boundary has `cum_before >= top_p` and is zeroed out.
4. **Renormalization:** Scattering `sorted_p[keep_sorted]` back into original vocabulary indices via `order[keep_sorted]` and dividing by `np.sum(filtered)` guarantees probabilities sum to `1.0`.

## Complexity and Tradeoffs

Sorting the vocabulary takes `O(V log V)` time and `O(V)` memory. When `top_k` is small relative to `V`, `np.argpartition` reduces top-k selection to `O(V)`, though sorting the full vector keeps the code simpler and handles combined top-k + top-p cleanly.

## Edge Cases and Production Lessons

- **Order sensitivity:** Applying top-p *before* renormalization after top-k changes the effective mass threshold; renormalizing between stages matches standard HF/vLLM semantics.
- **Floating-point ties:** `cumsum(p) - p` can produce tiny negative values like `-1e-16`, which is harmless here because `keep_sorted[0] = True` protects the top token.
- **Production note:** Serving engines apply filtering in logit space (setting masked logits to `-inf`) inside fused CUDA kernels to avoid extra softmax passes over 100k+ token vocabularies.
