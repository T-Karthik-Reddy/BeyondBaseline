# Editorial: LoRA Forward, Backward & Weight Merge

Low-Rank Adaptation (LoRA) freezes a pretrained linear weight matrix `W` of shape `(d_out, d_in)` and parameterizes the weight update as a scaled product of two low-rank matrices `B` `(d_out, r)` and `A` `(r, d_in)` with scaling factor `scale = alpha / r`.

## Forward Pass and Associativity
Mathematically, adding the adapter to the weight matrix gives:

```text
y = x @ (W + scale * B @ A).T = x @ W.T + scale * (x @ A.T) @ B.T
```

Because matrix multiplication is associative, we never materialize `B @ A` during training forward passes. Computing `h = x @ A.T` first shrinks the intermediate tensor to `(..., r)` before projecting back to `(..., d_out)` via `h @ B.T`.

## Exact Analytical Gradients
Flattening all leading batch and sequence dimensions into `N` rows produces `X` `(N, d_in)` and upstream gradient `G = dL/dy` `(N, d_out)`. With `H = X @ A.T` `(N, r)` and `Y_delta = scale * H @ B.T`, applying the matrix chain rule yields:

```text
dL/dB = scale * G.T @ H         # shape (d_out, r)
dL/dH = scale * G @ B           # shape (N, r)
dL/dA = (dL/dH).T @ X           # shape (r, d_in)
```

Notice the classic LoRA initialization asymmetry when `B = 0` and `A` is randomly initialized: on step 0, `Y_delta = 0` so the model starts identically to the pretrained checkpoint, `dL/dA = 0` because `B = 0`, yet `dL/dB` is generally non-zero because `H = X @ A.T` is non-zero. On step 1, `B` moves away from zero, unlocking gradients into `A`.

## Complexity Analysis
Let `N` be the total number of tokens (product of leading dimensions).
- **Forward pass:** `O(N * d_in * d_out + N * r * (d_in + d_out))`. When `r << min(d_in, d_out)`, the adapter overhead is a tiny fraction of the base projection.
- **Backward pass:** `O(N * r * (d_in + d_out))` FLOPs and `O(r * (d_in + d_out))` parameter memory — completely avoiding the `O(d_in * d_out)` gradient buffer for `W`.
- **Weight merge:** `O(r * d_in * d_out)` once before serving. After merging into `W_merged`, inference latency is strictly zero-overhead relative to the base linear layer.

## Edge Cases
- **3D and higher-rank activations:** Transformers pass `(batch, seq, d_in)`. Reshaping to `(-1, d_in)` for gradient accumulation ensures every token contributes cleanly to `grad_A` and `grad_B`.
- **Zero-initialized `B`:** Must yield zero adapter output and exact zero `grad_A` while still producing accurate `grad_B`.
- **Rank `r = 1`:** Broadcasting or accidental `squeeze()` calls break `r = 1` shapes. Always preserve explicit 2D shapes for `A`, `B`, `grad_A`, and `grad_B`.
- **Invalid inputs:** Non-2D weights, mismatched inner/outer dimensions, or `r <= 0` must raise `ValueError`.

## Production Pitfalls
- **In-place merging:** Writing `W += scale * B @ A` corrupts the base weights when serving multiple tenants/adapters from a single frozen base model. Always return a fresh copy when merging, or keep adapters unmerged in multi-LoRA serving systems (like S-LoRA or Punica).
- **Forgetting `alpha / r` scaling:** Dropping `scale` silently explodes or vanishes the update magnitude when sweeping ranks `r`, invalidating tuned learning rates.
- **Using `float16` for weight merge:** Merging small low-rank updates directly into `float16` base weights can suffer catastrophic rounding loss; accumulate in `float32`/`float64` before casting down for inference.

## Alternative Formulation
The alternative solution computes `lora_forward` and `lora_backward` using `np.einsum`, which expresses the arbitrary leading dimensions cleanly without manual reshaping while producing identical results.
