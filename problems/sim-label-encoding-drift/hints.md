## Hint 1: Conceptual
Check train/test vocabulary consistency, out-of-vocabulary handling, and whether mutating a row's own label changes its encoded feature value.

## Hint 2: Diagnostic
- Pass `train_cats=["a", "b", "c"]` and `test_cats=["b", "c"]` into `encode_splits`.
- Call `enc.transform(["never_seen"])` after fitting on `["a", "b"]`.
- Add `+100.0` to `targets[0]` in fold `0` and check whether `oof_target_encode(...)[0]` moves.

## Hint 3: Implementation
- In `pipeline.py`, reuse the fitted `train_enc` via `train_enc.transform(test_cats)`.
- In `encoder.py`, return `self.mapping_.get(v, self.unknown_id)`.
- In `target_encoder.py`, compute `global_mean`, `sums`, and `counts` inside each fold loop strictly over `folds != fold`.
