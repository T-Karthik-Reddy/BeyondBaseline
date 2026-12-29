import numpy as np


def _stable_softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x)
    e = np.exp(s)
    return e / np.sum(e)


def filter_distribution(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if temperature <= 0.0:
        out = np.zeros_like(x)
        out[int(np.argmax(x))] = 1.0
        return out

    probs = _stable_softmax(x / float(temperature))

    if top_k is not None and 0 < top_k < len(probs):
        order = np.argsort(probs)[::-1]
        keep_mask = np.zeros_like(probs, dtype=bool)
        keep_mask[order[:top_k]] = True
        probs = np.where(keep_mask, probs, 0.0)
        probs = probs / np.sum(probs)

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cum_before = np.cumsum(sorted_p) - sorted_p
        keep_sorted = cum_before < float(top_p)
        keep_sorted[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep_sorted]] = sorted_p[keep_sorted]
        probs = filtered / np.sum(filtered)

    return probs
