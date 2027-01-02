## Hint 1: Conceptual
The Switch-Transformer auxiliary loss multiplies two vectors: `f` (actual fraction of selections routed to each expert, non-differentiable) and `P` (mean softmax probability, differentiable). Their scaled dot product `E * dot(f, P)` equals `1.0` when balanced and approaches `E` when every token collapses to one expert.

## Hint 2: Diagnostic
If your `dropped_count` is wrong when `T * top_k` is not evenly divisible by `E`, check `math.ceil(capacity_factor * T * top_k / E)` and make sure capacity is enforced **after** selecting Top-K (do not skip computing `f` on pre-capacity selections).

## Hint 3: Implementation
Use `np.bincount(selected.astype(np.intp).ravel(), minlength=E)` for Pyodide-safe integer counting (avoiding `int64` dtype issues in 32-bit environments). Subtract `gate_logits.max(axis=-1, keepdims=True)` before `np.exp` so large logits never overflow to `NaN`.
