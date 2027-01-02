from __future__ import annotations

import numpy as np

from attention import masked_attention
from masking import expand_key_mask
from pooling import masked_mean_pool


def run_diagnosis() -> None:
    # 1. Catch wrong mask broadcast axis (B, S, 1) instead of (B, 1, S)
    valid_mask = np.array([[True, True, False, False]])
    expanded = expand_key_mask(valid_mask)
    assert expanded.shape == (1, 1, 4), f"expected key mask shape (1, 1, 4), got {expanded.shape}"

    # 2. Catch zero-mask instead of -inf before softmax (and padded key leakage)
    rng = np.random.default_rng(7)
    q = rng.normal(size=(1, 4, 4))
    k = rng.normal(size=(1, 4, 4))
    v = rng.normal(size=(1, 4, 4))
    _, weights = masked_attention(q, k, v, valid_mask)
    pad_mass = float(np.max(weights[:, :, 2:]))
    assert pad_mass < 1e-9, f"padded key positions received non-zero attention weight: {pad_mass}"

    # 3. Catch mean pooling dividing by padded length S instead of valid token count
    hidden = np.array([[[2.0, 4.0], [6.0, 8.0], [99.0, -99.0], [99.0, -99.0]]])
    pooled = masked_mean_pool(hidden, valid_mask)
    expected = np.array([[4.0, 6.0]])
    assert np.allclose(pooled, expected), f"expected pooled {expected}, got {pooled}"
