# Editorial: Ranking Metrics (DCG@K & NDCG@K)

## Core Intuition & Math

Unlike accuracy or precision, ranking metrics reward placing the best results at the very top. Discounted Cumulative Gain at cutoff `K` (`DCG@K`) combines exponential relevance gain with logarithmic position decay:

`DCG@K = Σᵢ₌₀ᵏ⁻¹ (2^(relᵢ) − 1) / log₂(i + 2)`

Exponential gain (`2^rel − 1`) separates highly relevant items (`rel = 3 → 7`) sharply from marginally relevant ones (`rel = 1 → 1`). The divisor `log₂(i + 2)` gives position `0` no discount (`log₂(2) = 1.0`), position `1` divisor `≈ 1.585`, and smoothly decaying weight afterward.

Dividing by Ideal DCG (`IDCG@K`)—the `DCG@K` of the **entire** list sorted descending—normalizes scores to `[0, 1]`:

`NDCG@K = DCG@K / IDCG@K`

## Algorithm Walkthrough

1. **Slice and guard:** Convert `relevances` to `float64` and slice `[:k]` into `rel`. Return `0.0` if `rel.size == 0` (empty list or `k <= 0`).
2. **Precompute discounts:** `discounts = np.log2(np.arange(2, rel.size + 2))`. Both `rel` and `ideal` share length `min(k, N)`.
3. **Compute `DCG@K`:** `dcg = float(np.sum((np.power(2.0, rel) - 1.0) / discounts))`.
4. **Compute `IDCG@K`:** Sort the **full** `relevances` array descending (`[::-1]`), then slice `[:k]`, and apply the same formula.
5. **Safe division:** Return `0.0 if idcg == 0.0 else dcg / idcg`.

## Complexity

Let `N = len(relevances)` and `m = min(N, k)`.

- **Time:** `O(N log N)` for sorting the full list (`np.partition` lowers this to `O(N + m log m)` when `k ≪ N`).
- **Space:** `O(N)` for array copies.

## Edge Cases & Numerical Pitfalls

- **Sorting after slicing:** A classic bug sorts only `relevances[:k]`, hiding highly relevant items beyond rank `k` and inflating `NDCG@K`.
- **`k > N`:** Sizing `discounts` from `rel.size` prevents shape mismatches when `k` exceeds the list length.
- **All-zero relevances:** Explicitly returning `0.0` when `idcg == 0.0` avoids `0.0 / 0.0 = NaN`.
- **Negative labels:** Standard NDCG requires `rel ≥ 0`; negative values produce negative gains and can cancel out `IDCG`.

## Production Lessons

When macro-averaging NDCG across queries, decide explicitly whether zero-IDCG queries (no positive items) are scored as `0.0` or excluded. Because `NDCG@K` is non-differentiable, learning-to-rank pipelines optimize smooth surrogates like LambdaMART or listwise softmax losses that approximate NDCG gradients.
