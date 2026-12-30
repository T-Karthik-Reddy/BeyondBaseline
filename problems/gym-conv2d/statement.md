# 2D Convolution, Forward & Backward

Implement the convolution layer used in CNNs with **NumPy** only. As in deep learning libraries, the filter is **not** flipped.

## `conv2d(x, w, b, stride=1, pad=0)`
| Argument | Shape |
|---|---|
| `x` | `(N, C, H, W)` |
| `w` | `(F, C, KH, KW)` |
| `b` | `(F,)` |

Pad the height and width with zeros on every side, then return an array of shape `(N, F, OH, OW)`:
```text
OH = floor((H + 2·pad − KH) / stride) + 1
OW = floor((W + 2·pad − KW) / stride) + 1
```

## `conv2d_backward(grad_out, x, w, stride=1, pad=0)`
`grad_out` is the gradient of the loss with respect to the layer's output. Return `(dx, dw, db)`, with the same shapes as `x`, `w` and `b`.

## What is tested
- Several channels and filters, filters that are not square, and any stride and padding
- Sizes where the stride does not reach the last row or column. Those pixels have zero gradient
- Gradients that match a numerical check
