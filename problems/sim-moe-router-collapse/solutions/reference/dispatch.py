import numpy as np


def top_k_weights(probs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select top-k expert indices and renormalized gating weights per token."""
    probs = np.asarray(probs, dtype=np.float64)
    n_tokens, n_experts = probs.shape
    k = min(int(k), n_experts)
    order = np.argsort(-probs, axis=-1, kind="stable")
    indices = order[:, :k]
    raw_weights = np.take_along_axis(probs, indices, axis=-1)
    denom = np.sum(raw_weights, axis=-1, keepdims=True)
    norm_weights = np.where(denom > 0.0, raw_weights / np.maximum(denom, 1e-12), 1.0 / k)
    return indices, norm_weights
