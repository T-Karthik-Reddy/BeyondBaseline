import numpy as np
import pandas as pd

from data_gen import KNOWN_CATEGORIES


class OnlineCategoryEncoder:
    """Alternative vectorized encoder with fixed-capacity ring state."""

    def __init__(self, categories: list[str] | None = None, max_state_size: int = 64):
        cats = list(categories) if categories is not None else list(KNOWN_CATEGORIES)
        self.mapping = {c: idx for idx, c in enumerate(cats)}
        self.unk_idx = len(self.mapping)
        self.max_state_size = max(1, int(max_state_size))
        self.state: dict[int, str] = {}
        self._cursor = 0

    @property
    def num_classes(self) -> int:
        return len(self.mapping) + 1

    def transform(self, values) -> np.ndarray:
        s = pd.Series(values, dtype="object")
        mapped = s.map(self.mapping).fillna(self.unk_idx).to_numpy(dtype=np.int64)
        oov_mask = mapped == self.unk_idx
        if np.any(oov_mask):
            # Record at most a small bounded sample of OOV keys in ring buffer
            oov_vals = s[oov_mask].iloc[:8].tolist()
            for v in oov_vals:
                slot = self._cursor % self.max_state_size
                self.state[slot] = "__MISSING__" if pd.isna(v) else str(v)
                self._cursor += 1
        return mapped
