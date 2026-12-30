## Hint 1: Conceptual
One output value is the sum of a patch multiplied by a filter, plus a bias. In the backward pass, that output's gradient flows to exactly the same patch and the same filter.

## Hint 2: Diagnostic
Start with `stride=1, pad=0` and one channel. If only the strided case fails, check that the patch starts at `i * stride`. If only the padded case fails, check that you removed the padding from `dx`.

## Hint 3: Implementation
For every output position `(i, j)`, take `patch = xp[:, :, i*s:i*s+KH, j*s:j*s+KW]` and `g = grad_out[:, :, i, j]`:
- `dw += np.einsum("nf,nchw->fchw", g, patch)`
- the same region of the padded `dx` gets `+= np.einsum("nf,fchw->nchw", g, w)`

Use `+=`, because patches overlap.
