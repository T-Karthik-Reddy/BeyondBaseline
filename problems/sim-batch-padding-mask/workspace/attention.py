from __future__ import annotations

import numpy as np

from masking import expand_key_mask


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def masked_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention with key padding mask.

    Args:
        q, k, v: float arrays of shape (B, S, D)
        valid_mask: bool array of shape (B, S), True for real tokens, False for PAD.
    Returns:
        (output, weights) with shapes (B, S, D) and (B, S, S).
    """
    d_k = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)
    key_mask = expand_key_mask(valid_mask)
    # BUG 1: fills padded logits with 0.0 instead of -inf before softmax.
    masked_scores = np.where(key_mask, scores, 0.0)
    weights = softmax(masked_scores, axis=-1)
    out = np.matmul(weights, v)
    return out, weights
