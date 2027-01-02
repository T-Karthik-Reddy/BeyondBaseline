import numpy as np


class EmbeddingVersionMismatchError(ValueError):
    """Raised when the index embedding version does not match the query encoder version."""


def _base_vector(text: str, dim: int = 8) -> np.ndarray:
    """Deterministic bag-of-tokens feature vector for text."""
    vec = np.zeros(dim, dtype=np.float64)
    for token in text.lower().split():
        h = sum((i + 1) * ord(ch) for i, ch in enumerate(token))
        bucket = h % dim
        vec[bucket] += 1.0 + 0.1 * ((h // dim) % 5)
    return vec


class EncoderV1:
    version = "v1"

    def __init__(self, dim: int = 8):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([_base_vector(t, self.dim) for t in texts], axis=0)


class EncoderV2:
    version = "v2"

    def __init__(self, dim: int = 8):
        self.dim = dim
        rng = np.random.default_rng(905)
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        self._rotation = q

    def encode(self, texts: list[str]) -> np.ndarray:
        base = np.stack([_base_vector(t, self.dim) for t in texts], axis=0)
        return base @ self._rotation
