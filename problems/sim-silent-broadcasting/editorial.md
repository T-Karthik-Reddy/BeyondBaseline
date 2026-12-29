# Editorial: Preventing Silent Tensor & Shape Bugs in NumPy

1. **The `(N,) - (N, 1)` Broadcasting Trap**: In NumPy, trailing dimensions align right-to-left: `(N,)` becomes `(1, N)`, which broadcasts against `(N, 1)` into `(N, N)`. Always canonicalize or assert exact tensor rank (`reshape(-1)` after verifying compatible `(N,)` / `(N, 1)` shapes) in loss functions.
2. **LayerNorm vs BatchNorm Axis**: LayerNorm normalizes each sample independently across its feature dimension (`axis=-1`). Reducing over `axis=0` couples independent examples in the batch and breaks deterministic single-sample inference.
3. **In-Place Aliasing on Residual Skips**: Assigning `skip = x; h = x` creates two views of the exact same buffer. Any in-place operation on `h` silently mutates both `skip` and the caller's array. Use `np.array(x, copy=True)` and out-of-place activations (`np.maximum(0.0, ...)`).
