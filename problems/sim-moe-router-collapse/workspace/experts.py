import numpy as np


class ExpertFFN:
    """Simple deterministic feed-forward expert."""

    def __init__(self, dim: int, hidden_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, np.sqrt(1.0 / dim), size=(dim, hidden_dim))
        self.w2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, dim))
        self.b2 = np.zeros(dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ self.w1)
        return h @ self.w2 + self.b2
