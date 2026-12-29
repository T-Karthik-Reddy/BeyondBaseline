import numpy as np


def _sm(a):
    z = a - np.amax(a, axis=-1, keepdims=True)
    return np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True)


def full_causal_attention(Q, K, V):
    Q, K, V = map(lambda a: np.asarray(a, dtype=np.float64), (Q, K, V))
    scale = Q.shape[-1] ** -0.5
    logits = (Q @ K.T) * scale
    upper = np.triu(np.ones((Q.shape[0], K.shape[0]), dtype=bool), k=1)
    logits = np.where(upper, -1e9, logits)
    return _sm(logits) @ V


def cached_step(q_t, k_t, v_t, cache):
    q_t, k_t, v_t = map(lambda a: np.asarray(a, dtype=np.float64), (q_t, k_t, v_t))
    k_all = k_t if cache is None else np.vstack([cache["k"], k_t])
    v_all = v_t if cache is None else np.vstack([cache["v"], v_t])
    scale = q_t.shape[-1] ** -0.5
    out = _sm((q_t @ k_all.T) * scale) @ v_all
    return out, {"k": k_all, "v": v_all}
