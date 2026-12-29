import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def full_causal_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    t, d = Q.shape
    scores = (Q @ K.T) / np.sqrt(d)
    mask = np.tril(np.ones((t, t), dtype=bool))
    scores = np.where(mask, scores, -np.inf)
    return _softmax(scores) @ V


def cached_step(
    q_t: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    cache: dict | None,
) -> tuple[np.ndarray, dict]:
    q_t = np.asarray(q_t, dtype=np.float64)
    k_t = np.asarray(k_t, dtype=np.float64)
    v_t = np.asarray(v_t, dtype=np.float64)
    if cache is None:
        k_all = k_t.copy()
        v_all = v_t.copy()
    else:
        k_all = np.concatenate([cache["k"], k_t], axis=0)
        v_all = np.concatenate([cache["v"], v_t], axis=0)
    scores = (q_t @ k_all.T) / np.sqrt(q_t.shape[-1])
    out_t = _softmax(scores) @ v_all
    return out_t, {"k": k_all, "v": v_all}
