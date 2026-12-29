## Hint 1 — Conceptual
Top-k caps the number of candidate tokens; top-p caps the cumulative probability mass. When both are enabled, apply top-k first, renormalize (or work directly on filtered scores), then apply top-p.

## Hint 2 — Diagnostic
Watch the off-by-one bug in top-p! If probabilities are `[0.6, 0.25, 0.15]` and `top_p = 0.7`, cumulative sums are `[0.6, 0.85, 1.0]`. You must **include** the token that crosses `0.7` (i.e. keep indices `0` and `1`), not drop it!

## Hint 3 — Implementation
Compute `shifted = np.cumsum(sorted_probs) - sorted_probs`. Drop sorted positions where `shifted >= top_p` — this naturally keeps index `0` (`0.0 < top_p`) AND the exact crossing token!
