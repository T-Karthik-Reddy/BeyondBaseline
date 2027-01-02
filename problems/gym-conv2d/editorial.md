# Editorial: 2D Convolution, Forward & Backward

Deep learning libraries implement `conv2d` as **cross-correlation**: the filter `w` slides over the input without flipping. Given `x` of shape `(N, C, H, W)`, filters `w` of shape `(F, C, KH, KW)`, and bias `b` of shape `(F,)`, zero-padding by `pad` on every spatial edge yields `xp` of shape `(N, C, H + 2·pad, W + 2·pad)`.

## Core Intuition & Math

Each output element `(n, f, i, j)` dots filter `f` with its input patch and adds `b[f]`:

```text
OH = floor((H + 2·pad - KH) / stride) + 1
OW = floor((W + 2·pad - KW) / stride) + 1
out[n, f, i, j] = b[f] + Σ_{c,u,v} xp[n, c, i·s + u, j·s + v] · w[f, c, u, v]
```

By the chain rule, given upstream gradient `g = grad_out` of shape `(N, F, OH, OW)`:

- **`db`**: `b[f]` adds to every image and position, so `db = g.sum(axis=(0, 2, 3))`.
- **`dw`**: `dw[f, c, u, v]` sums `g[n, f, i, j] · xp[n, c, i·s + u, j·s + v]` over `(n, i, j)`.
- **`dxp`**: each output scatters `g[n, f, i, j] · w[f, c, u, v]` back onto its patch. Overlapping patches must **accumulate** (`+=`).

Slice off the border using `dxp[:, :, pad:pad+H, pad:pad+W]`, which stays valid when `pad == 0` (unlike `pad:-pad`).

## Solution Walkthrough

The **reference solution** loops over output coordinates `(i, j)` and contracts each `(N, C, KH, KW)` patch with `w` via `np.einsum`.

The **alternative solution** flips the loop to iterate over filter cells `(u, v)`. For each cell, `slice(u, u + stride * oh, stride)` selects every input pixel touched by that weight across the full grid in one NumPy view and contracts everything in a single `np.einsum`.

## Complexity

Both perform `O(N · F · C · OH · OW · KH · KW)` multiply-adds and allocate `O(N · C · (H + 2·pad) · (W + 2·pad))` for `xp` and `dxp`. Looping over `(u, v)` shrinks Python loop overhead from `OH · OW` steps to `KH · KW` (just 9 for `3×3` filters).

## Edge Cases & Pitfalls

- **Using `=` instead of `+=` for `dxp`:** Passes only when `stride >= max(KH, KW)` because patches do not overlap.
- **Unreachable border pixels:** With `H=6`, `KH=3`, `stride=2`, `OH=2` covers rows `0..4`. Row `5` is never read and must remain in `dx` with gradient `0`.
- **Non-square kernels and `pad=0`:** Never assume `KH == KW` or use `-pad` in slice ends.

## Production Lessons

Production frameworks lower convolution to matrix multiplication (`im2col` + GEMM), Winograd transforms for `3×3` filters, or implicit-GEMM Tensor Core kernels (cuDNN) to maximize arithmetic intensity and fuse bias/activation in registers.
