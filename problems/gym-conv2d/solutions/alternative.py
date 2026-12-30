import numpy as np


def _padded(x, pad):
    n, c, h, w = x.shape
    out = np.zeros((n, c, h + 2 * pad, w + 2 * pad))
    out[:, :, pad:pad + h, pad:pad + w] = x
    return out


def _seen_by(u, v, stride, oh, ow):
    """All input pixels that filter cell (u, v) touches, one per output position."""
    return (slice(None), slice(None), slice(u, u + stride * oh, stride), slice(v, v + stride * ow, stride))


def conv2d(x, w, b, stride=1, pad=0):
    xp = _padded(x, pad)
    kh, kw = w.shape[2:]
    oh, ow = (xp.shape[2] - kh) // stride + 1, (xp.shape[3] - kw) // stride + 1
    out = np.zeros((x.shape[0], w.shape[0], oh, ow)) + b[None, :, None, None]
    for u in range(kh):
        for v in range(kw):
            out += np.einsum("nchw,fc->nfhw", xp[_seen_by(u, v, stride, oh, ow)], w[:, :, u, v])
    return out


def conv2d_backward(grad_out, x, w, stride=1, pad=0):
    xp = _padded(x, pad)
    oh, ow = grad_out.shape[2:]
    dxp, dw = np.zeros_like(xp), np.zeros(w.shape)
    for u in range(w.shape[2]):
        for v in range(w.shape[3]):
            seen = _seen_by(u, v, stride, oh, ow)
            dw[:, :, u, v] = np.einsum("nfhw,nchw->fc", grad_out, xp[seen])
            dxp[seen] += np.einsum("nfhw,fc->nchw", grad_out, w[:, :, u, v])
    return dxp[:, :, pad:pad + x.shape[2], pad:pad + x.shape[3]], dw, np.einsum("nfhw->f", grad_out)
