from __future__ import annotations

import numpy as np

from encoder import CategoryEncoder
from pipeline import encode_splits
from target_encoder import oof_target_encode


def run_diagnosis() -> None:
    # 1. Catch encoder fit separately on train and test (swapped IDs)
    res = encode_splits(
        train_cats=["apple", "banana", "cherry"],
        test_cats=["banana", "cherry"],
        train_targets=np.array([0.0, 1.0, 1.0]),
        train_folds=np.array([0, 1, 2]),
    )
    assert res["mapping"] == {"apple": 0, "banana": 1, "cherry": 2}
    assert res["test_ids"] == [1, 2], f"test IDs drifted due to refitting: {res['test_ids']}"

    # 2. Catch unknown category mapped to valid class 0 instead of -1
    enc = CategoryEncoder(unknown_id=-1)
    enc.fit(["apple", "banana"])
    out = enc.transform(["apple", "zebra"])
    assert out == [0, -1], f"unknown category mapped to {out[1]} instead of -1"

    # 3. Catch out-of-fold target encoder leaking validation rows
    cats = ["x", "x", "y", "y"]
    y_a = np.array([0.0, 1.0, 0.0, 1.0])
    y_b = np.array([100.0, 1.0, 0.0, 1.0])  # change only row 0 (fold 0)
    folds = np.array([0, 1, 0, 1])
    enc_a = oof_target_encode(cats, y_a, folds, smoothing=0.0)
    enc_b = oof_target_encode(cats, y_b, folds, smoothing=0.0)
    assert np.isclose(enc_a[0], enc_b[0]), (
        f"fold-0 target encoding depended on its own validation label: {enc_a[0]} vs {enc_b[0]}"
    )
    assert np.isclose(enc_a[0], 1.0), f"expected out-of-fold mean 1.0 for row 0, got {enc_a[0]}"
