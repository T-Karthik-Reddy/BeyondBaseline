# The Phantom Padding: Attention Masks & Mean Pooling Drift

A batched transformer encoder passed every test at `batch_size=1` with equal-length sequences. When deployed with dynamic padding, short user queries produced completely different embeddings depending on the length of the longest sequence in the same batch.

## How it should behave

- `expand_key_mask(valid_mask)` maps a `(B, S)` boolean mask to shape `(B, 1, S)` so it broadcasts across queries and masks padded **key** columns.
- `masked_attention(q, k, v, valid_mask)` must suppress padded key logits with `-np.inf` (or an equivalent large negative value such as `-1e9`) before softmax so padded keys receive zero attention weight.
- `masked_mean_pool(hidden, valid_mask)` must sum over valid tokens and divide by the number of valid tokens per sequence (clamped to `>= 1.0`), not the padded sequence length `S`.
- Output and pooled embedding for a real prefix of a padded sequence must match running that sequence alone with no padding.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repository and raises an `AssertionError` on every single-bug mutant.

### 2. Patch
Fix the bugs in `masking.py`, `attention.py`, and `pooling.py` while keeping all function signatures intact.
