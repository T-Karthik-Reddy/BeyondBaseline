import numpy as np


def scaled_dot_product_attention(Q, K, V, causal=False, mask=None):
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    scale = float(Q.shape[-1]) ** -0.5
    logits = np.matmul(Q, np.swapaxes(K, -2, -1)) * scale

    if causal:
        tq, tk = logits.shape[-2], logits.shape[-1]
        upper = np.triu(np.ones((tq, tk), dtype=bool), k=1)
        logits = logits + np.where(upper, -1e9, 0.0)
    if mask is not None:
        logits = np.where(np.asarray(mask, dtype=bool), logits, -1e9)

    logits = logits - np.amax(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.add.reduce(probs, axis=-1, keepdims=True)
    return np.matmul(probs, V), probs
