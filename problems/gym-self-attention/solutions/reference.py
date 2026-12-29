import numpy as np


def _stable_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    d_k = Q.shape[-1]
    scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(d_k)

    if causal:
        t_q, t_k = scores.shape[-2], scores.shape[-1]
        causal_allowed = np.tril(np.ones((t_q, t_k), dtype=bool))
        scores = np.where(causal_allowed, scores, -np.inf)

    if mask is not None:
        scores = np.where(np.asarray(mask, dtype=bool), scores, -np.inf)

    weights = _stable_softmax(scores)
    output = weights @ V
    return output, weights
