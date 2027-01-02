# Editorial: The Phantom Padding

Padding bugs are notorious because they vanish whenever all sequences in a batch share the same length—exactly the case in most toy unit tests and `batch_size=1` sanity checks. In production serving, where requests are padded to the longest item in a batch, all three defects silently destroy batch invariance.

## Root Causes and Math/Intuition

1. **Masking with `0.0` instead of `-inf` (`attention.py`).** Softmax computes `exp(z_j) / sum_k exp(z_k)`. Replacing a padded logit with `0.0` yields `exp(0.0) = 1.0`, which is often *larger* than negative dot-product scores on real tokens. As a result, real tokens attend heavily to garbage `<PAD>` value vectors. Only `-inf` (or a large negative sentinel like `-1e9` in float32/float64) maps through `exp` to `0.0`, guaranteeing zero attention probability mass on padded keys.

2. **Wrong broadcast axis (`masking.py`).** Attention score matrices have shape `(B, S_query, S_key)`. Expanding `valid_mask` of shape `(B, S)` to `(B, S, 1)` masks **rows** (queries) instead of **columns** (keys). Every valid query row keeps attending to padded key columns, while padded query rows get masked uniformly across all keys (producing `NaN` when combined with `-inf` because `max` of an all-`-inf` row is `-inf` and `-inf - (-inf)` is `NaN`). Expanding to `(B, 1, S)` masks padded keys for every query row.

3. **Dividing by padded length `S` (`pooling.py`).** Zeroing out padded token vectors in the numerator (`hidden * mask`) only prevents garbage values from adding to the sum. Dividing by `hidden.shape[1]` (`S`) scales every embedding down by the factor `L_valid / S`. A 3-token query batched alongside a 60-token document loses 95% of its vector norm. Dividing by `max(sum(mask, axis=1), 1.0)` preserves the exact mean of valid tokens and avoids division by zero on degenerate empty masks.

## Production Failure Signature

Teams see cosine-similarity retrieval scores fluctuate whenever batch size or neighbor lengths change, sudden `NaN` losses during mixed-length training, and degraded accuracy specifically on short queries.

## Complexity

For batch size `B`, sequence length `S`, and hidden dimension `D`: mask expansion takes `O(B * S)` view metadata (`O(1)` copy), scaled dot-product attention runs in `O(B * S * S * D)` time and `O(B * S * S)` score memory, and masked mean pooling runs in `O(B * S * D)` time and `O(B * D)` output memory.

## Prevention

Always add a **batch-invariance test** to deep learning pipelines: run sequence `i` alone with no padding, run it again inside a padded batch with extreme sentinel values (e.g., `1e6` or `-1e6`) in padded slots, and assert exact equality on both valid attention outputs and pooled embeddings.
