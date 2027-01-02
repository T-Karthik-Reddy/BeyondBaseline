## Hint 1: Conceptual
Compare a short sequence run alone (no padding) against the exact same sequence padded to length `S = 6` inside a batch. All valid token representations and pooled vectors should match numerically.

## Hint 2: Diagnostic
- Check `expand_key_mask(valid_mask).shape`: is the singleton dimension on the query axis or key axis?
- Inspect `weights[:, :, pad_indices]` after softmax: `exp(0) == 1`, not `0`.
- Test `masked_mean_pool` on a tensor where padded positions contain `99.0` and check whether the mean shrinks toward zero.

## Hint 3: Implementation
- Return `mask[:, None, :]` in `expand_key_mask`.
- Fill masked scores with `-np.inf` (or `-1e9`) in `masked_attention`.
- Divide by `np.maximum(np.sum(mask, axis=1), 1.0)` in `masked_mean_pool`.
