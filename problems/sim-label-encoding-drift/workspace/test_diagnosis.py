from __future__ import annotations

import numpy as np

from encoder import CategoryEncoder
from pipeline import encode_splits


def run_diagnosis() -> None:
    """Smoke check that passes on the clean repo when train/test share identical vocab.

    TODO: Strengthen this test to catch:
      1. Encoder fit separately on train and test (swapped IDs)
      2. Unknown categories mapped to valid class 0 instead of -1
      3. Out-of-fold target encoder leaking validation rows into fold means
    """
    enc = CategoryEncoder(unknown_id=-1)
    ids = enc.fit_transform(["a", "b", "a"])
    assert ids == [0, 1, 0]

    res = encode_splits(
        train_cats=["a", "b", "a", "b"],
        test_cats=["a", "b"],
        train_targets=np.array([1.0, 0.0, 1.0, 0.0]),
        train_folds=np.array([0, 0, 1, 1]),
    )
    assert res["test_ids"] == [0, 1]
