# Groundhog Day Training Loop

A training pipeline was audited after three puzzling symptoms appeared in production:

1. Training loss memorizes a tiny subset of examples and barely improves across epochs.
2. Preempting and resuming a run from a checkpoint produces a completely different trajectory than running uninterrupted.
3. Validation accuracy spikes to suspiciously near-perfect levels immediately on the first epoch.

## Your Repository

- `sampler.py` — `sample_batches(indices, batch_size, num_batches, seed)` draws mini-batch index lists.
- `checkpoint.py` — `save_checkpoint(step, weights, rng)` and `load_checkpoint(ckpt, fallback_seed)` serialize and restore training state.
- `splitter.py` — `split_train_val(n_samples, val_frac, seed)` partitions indices into train and validation sets.
- `trainer.py` — orchestrates the split, batch sampling, and checkpoint pause/resume check.
- `test_diagnosis.py` — currently contains a smoke test that only checks output lengths for a single batch.

## Your Task

1. Identify the **three real bugs** (and ignore the two distractors in `diagnosis_items`).
2. Add assertions to `run_diagnosis()` in `test_diagnosis.py` that pass on the fixed repo and fail on each single-bug mutant.
3. Fix `sampler.py`, `checkpoint.py`, and `splitter.py` so batches advance a persistent RNG stream, checkpoint resume reproduces the exact uninterrupted RNG sequence, and train/validation splits are strictly disjoint.
