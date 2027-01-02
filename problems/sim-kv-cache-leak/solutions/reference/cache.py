import numpy as np


class KVCache:
    """Fixed-capacity key/value cache for autoregressive decoding."""

    def __init__(self, max_len: int, head_dim: int):
        self.max_len = int(max_len)
        self.head_dim = int(head_dim)
        self.k: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.total_seen = 0

    def __len__(self) -> int:
        return 0 if self.k is None else int(self.k.shape[0])

    def clear(self) -> None:
        self.k = None
        self.v = None
        self.total_seen = 0

    def append(self, k_new: np.ndarray, v_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k_new = np.asarray(k_new, dtype=np.float64)
        v_new = np.asarray(v_new, dtype=np.float64)
        if self.k is None:
            self.k = k_new.copy()
            self.v = v_new.copy()
        else:
            self.k = np.concatenate([self.k, k_new], axis=0)
            self.v = np.concatenate([self.v, v_new], axis=0)

        self.total_seen += int(k_new.shape[0])

        if self.k.shape[0] > self.max_len:
            self.k = self.k[-self.max_len :]
            self.v = self.v[-self.max_len :]

        return self.k, self.v
