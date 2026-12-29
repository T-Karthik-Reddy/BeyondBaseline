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

    def _record_oov(self, key: str) -> None:
        if key in self.state:
            self.state.move_to_end(key)
            self.state[key] += 1
        else:
            if len(self.state) >= self.max_state_size:
                self.state.popitem(last=False)
            self.state[key] = 1

    def transform(self, values) -> np.ndarray:
        mapping = self.mapping
        unk = self.unk_idx
        out = np.empty(len(values), dtype=np.int64)
        for i, val in enumerate(values):
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                out[i] = unk
                self._record_oov("__MISSING__")
                continue
            key = str(val)
            idx = mapping.get(key, -1)
            if idx >= 0:
                out[i] = idx
            else:
                out[i] = unk
                self._record_oov(key)
        return out
