from __future__ import annotations

import numpy as np

from attention import masked_attention
from pooling import masked_mean_pool


def run_diagnosis() -> None:
    """Smoke check that passes on the clean repo with unpadded inputs.

    TODO: Strengthen this test with padded sequences so it catches:
      1. Padded logits set to 0 instead of -inf before softmax
      2. Mean pooling dividing by padded length S instead of valid token count
      3. Key-padding mask broadcasting on axis (B, S, 1) instead of (B, 1, S)
    """
    rng = np.random.default_rng(0)
    q = rng.normal(size=(1, 3, 4))
    k = rng.normal(size=(1, 3, 4))
    v = rng.normal(size=(1, 3, 4))
    valid_mask = np.array([[True, True, True]])
    out, weights = masked_attention(q, k, v, valid_mask)
    pooled = masked_mean_pool(out, valid_mask)
    assert out.shape == (1, 3, 4)
    assert np.allclose(weights.sum(axis=-1), 1.0)
    assert pooled.shape == (1, 4)
