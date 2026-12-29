from collections import OrderedDict
import numpy as np
import pandas as pd

from data_gen import KNOWN_CATEGORIES


class OnlineCategoryEncoder:
    def __init__(self, categories: list[str] | None = None, max_state_size: int = 64):
        cats = list(categories) if categories is not None else list(KNOWN_CATEGORIES)
        self.mapping = {c: idx for idx, c in enumerate(cats)}
        self.unk_idx = len(self.mapping)
        self.max_state_size = max(1, int(max_state_size))
        self.state: OrderedDict[str, int] = OrderedDict()

    @property
    def num_classes(self) -> int:
        return len(self.mapping) + 1

    def transform(self, values) -> np.ndarray:
        out = np.empty(len(values), dtype=np.int64)
        for i, val in enumerate(values):
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                # BUG: maps null/missing values to index 0 (collides with 'retail'!)
                out[i] = 0
                continue
            key = str(val)
            if key in self.mapping:
                out[i] = self.mapping[key]
            else:
                # BUG: maps unseen categories to index 0 (collides with 'retail'!)
                out[i] = 0
        return out
