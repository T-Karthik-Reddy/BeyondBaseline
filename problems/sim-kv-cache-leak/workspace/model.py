import numpy as np


class ToyProjections:
    """Deterministic linear projections for the KV-cache decoder simulator."""

    def __init__(self, vocab_size: int = 32, dim: int = 8, seed: int = 902):
        rng = np.random.default_rng(seed)
        self.embed = rng.normal(0.0, 0.5, size=(vocab_size, dim))
        self.wq = rng.normal(0.0, 0.35, size=(dim, dim))
        self.wk = rng.normal(0.0, 0.35, size=(dim, dim))
        self.wv = rng.normal(0.0, 0.35, size=(dim, dim))
        self.wo = rng.normal(0.0, 0.35, size=(dim, vocab_size))

    def qkv(self, token_ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self.embed[np.asarray(token_ids, dtype=np.int64)]
        return x @ self.wq, x @ self.wk, x @ self.wv

    def logits(self, hidden: np.ndarray) -> np.ndarray:
        return hidden @ self.wo
