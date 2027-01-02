# LoRA Forward, Backward & Weight Merge

Low-Rank Adaptation (LoRA) freezes a pretrained linear layer `W` of shape `(d_out, d_in)` and learns a rank-`r` update scaled by `alpha / r`:

```text
scale = alpha / r
y = x @ W.T + scale * (x @ A.T @ B.T)
```

where:
- `x` has shape `(..., d_in)` (at least 2D, e.g., `(batch, d_in)` or `(batch, seq, d_in)`)
- `W` has shape `(d_out, d_in)`
- `A` has shape `(r, d_in)`
- `B` has shape `(d_out, r)`
- `r >= 1` and `r <= min(d_in, d_out)` (no hard requirement to reject `r > min`, but `r <= 0` or shape mismatches must raise `ValueError`)

Implement three functions in **NumPy** only.

## 1. `lora_forward(x, W, A, B, alpha)`
- Return the output array `y` of shape `(..., d_out)` as `float64`.
- Do not modify `x`, `W`, `A`, or `B`.
- Validate that `W.shape == (d_out, d_in)`, `A.shape == (r, d_in)`, `B.shape == (d_out, r)`, `x.shape[-1] == d_in`, and `r >= 1`; otherwise raise `ValueError`.
- Note: avoid materializing the full `(d_out, d_in)` delta matrix `B @ A` during forward; compute `(x @ A.T) @ B.T` so activation memory stays low-rank.

## 2. `lora_backward(grad_y, x, A, B, alpha)`
Given upstream gradient `grad_y = dL/dy` with shape `(..., d_out)` matching `lora_forward`, return `(grad_A, grad_B)`:
- `grad_A` with shape `(r, d_in)` equal to `dL/dA`.
- `grad_B` with shape `(d_out, r)` equal to `dL/dB`.
- Handle arbitrary leading batch/sequence dimensions by flattening `x` to `(N, d_in)` and `grad_y` to `(N, d_out)`.
- Validate shapes and `r >= 1`; raise `ValueError` on mismatch.

## 3. `lora_merge(W, A, B, alpha)`
- Return a **new** array `W_merged = W + (alpha / r) * (B @ A)` with shape `(d_out, d_in)` as `float64`.
- Do not mutate `W` in place.
- Validate shapes and `r >= 1`; raise `ValueError` on mismatch.

## What is tested
- Exact forward outputs for 2D `(batch, d_in)` and 3D `(batch, seq, d_in)` inputs.
- Analytical gradients `grad_A` and `grad_B` match central finite differences to tight tolerance (`atol=1e-7, rtol=1e-6`).
- Zero-initialized `B` produces zero adapter delta and zero `grad_A`, while `grad_B` is non-zero (classic LoRA initialization property).
- `x @ lora_merge(W, A, B, alpha).T` matches `lora_forward(x, W, A, B, alpha)` to machine precision (`atol=1e-10`).
- Inputs are never mutated, and invalid shapes or `r == 0` raise `ValueError`.
