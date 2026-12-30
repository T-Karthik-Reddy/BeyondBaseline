import numpy as np


def _pad(x, pad):
    return np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 0) -> np.ndarray:
    xp = _pad(x, pad)
    kh, kw = w.shape[2:]
    oh = (xp.shape[2] - kh) // stride + 1
    ow = (xp.shape[3] - kw) // stride + 1
    out = np.empty((x.shape[0], w.shape[0], oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = xp[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[:, :, i, j] = np.einsum("nchw,fchw->nf", patch, w) + b
    return out


def conv2d_backward(grad_out: np.ndarray, x: np.ndarray, w: np.ndarray, stride: int = 1, pad: int = 0):
    xp = _pad(x, pad)
    kh, kw = w.shape[2:]
    dxp, dw = np.zeros(xp.shape), np.zeros(w.shape)
    for i in range(grad_out.shape[2]):
        for j in range(grad_out.shape[3]):
            region = (slice(None), slice(None), slice(i * stride, i * stride + kh), slice(j * stride, j * stride + kw))
            g = grad_out[:, :, i, j]
            dw += np.einsum("nf,nchw->fchw", g, xp[region])
            dxp[region] += np.einsum("nf,fchw->nchw", g, w)
    h, width = x.shape[2:]
    return dxp[:, :, pad:pad + h, pad:pad + width], dw, grad_out.sum(axis=(0, 2, 3))
