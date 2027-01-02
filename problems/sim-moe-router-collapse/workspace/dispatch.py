import numpy as np


def top_k_weights(probs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select top-k expert indices and gating weights per token."""
    probs = np.asarray(probs, dtype=np.float64)
    n_tokens, n_experts = probs.shape
    k = min(int(k), n_experts)
    order = np.argsort(-probs, axis=-1, kind="stable")
    indices = order[:, :k]
    raw_weights = np.take_along_axis(probs, indices, axis=-1)
    # BUG: top-k weights are NOT renormalized after masking out non-selected experts.
    return indices, raw_weights
