import numpy as np


def filter_distribution(logits, temperature=1.0, top_k=None, top_p=None):
    x = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        p = np.zeros_like(x)
        p[np.argmax(x)] = 1.0
        return p

    scaled = x / temperature
    scaled -= np.amax(scaled)
    p = np.exp(scaled)
    p /= np.sum(p)

    if top_k is not None and 0 < top_k < x.size:
        idx = np.argpartition(p, -top_k)[-top_k:]
        mask = np.zeros(x.size, dtype=bool)
        mask[idx] = True
        p = p * mask
        p /= np.sum(p)

    if top_p is not None and 0.0 < top_p < 1.0:
        idx = np.argsort(-p)
        running = 0.0
        keep = np.zeros(x.size, dtype=bool)
        for i in idx:
            keep[i] = True
            running += float(p[i])
            if running >= top_p:
                break
        p = p * keep
        p /= np.sum(p)

    return p
