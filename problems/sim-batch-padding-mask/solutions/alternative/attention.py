from __future__ import annotations

import numpy as np

from masking import expand_key_mask


def masked_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    d_k = q.shape[-1]
    scores = np.einsum("bid,bjd->bij", q, k) / np.sqrt(d_k)
    key_mask = expand_key_mask(valid_mask)
    masked_scores = scores + np.where(key_mask, 0.0, -1e9)
    shifted = masked_scores - np.max(masked_scores, axis=-1, keepdims=True)
    exp_s = np.exp(shifted) * key_mask.astype(np.float64)
    weights = exp_s / np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1e-12)
    out = np.einsum("bij,bjd->bid", weights, v)
    return out, weights
