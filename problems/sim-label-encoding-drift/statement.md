# Drifted Labels: Encoder Mismatch, Unknown Categories & Fold Leakage

A tabular ML pipeline looked remarkably strong in offline cross-validation, then collapsed in production: predictions shifted wildly on test batches missing a rare category, unseen values silently impersonated class `0`, and real-world metrics trailed CV by double digits.

## How it should behave

- `encode_splits` must fit `CategoryEncoder` **once** on `train_cats` and call `.transform(test_cats)` on the test split so integer IDs stay identical across splits.
- `CategoryEncoder.transform` must map any category absent from `mapping_` to `self.unknown_id` (`-1`), never to a valid class ID like `0`.
- `oof_target_encode(categories, targets, folds, smoothing)` must encode every row in fold `f` strictly from rows where `fold != f`, falling back to the out-of-fold global mean if a category does not appear in the training folds.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repository and raises an `AssertionError` on every single-bug mutant.

### 2. Patch
Fix the bugs in `pipeline.py`, `encoder.py`, and `target_encoder.py` while keeping all function signatures intact.
