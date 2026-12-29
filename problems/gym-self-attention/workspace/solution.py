import numpy as np


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # TODO: compute scaled scores, apply causal/custom masks, stable softmax, and V projection
    Q = np.asarray(Q, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    t_q = Q.shape[-2]
    t_k = np.asarray(K).shape[-2]
    out_shape = Q.shape[:-1] + (V.shape[-1],)
    w_shape = Q.shape[:-1] + (t_k,)
    return np.zeros(out_shape, dtype=np.float64), np.full(w_shape, 1.0 / t_k, dtype=np.float64)
