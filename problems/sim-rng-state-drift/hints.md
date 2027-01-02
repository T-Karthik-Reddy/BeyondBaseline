# Hints

1. **Repeating batches in `sampler.py`**: Inspect where the RNG seed is set relative to the `for _ in range(num_batches):` loop. Also prefer a local `np.random.default_rng(seed)` instance instead of mutating NumPy's global state.
2. **Broken resume in `checkpoint.py`**: Compare what `save_checkpoint` stores with what a `np.random.Generator` needs to continue from the exact same internal state (`rng.bit_generator.state`).
3. **Overlapping splits in `splitter.py`**: Check the slice indices for both `train_idx` and `val_idx` on `perm`. Do they cover disjoint halves of the permutation?
