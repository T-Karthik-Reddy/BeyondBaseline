import json

import numpy as np

from attention import masked_attention
from masking import expand_key_mask
from pooling import masked_mean_pool


def run_extract(seed: int = 913):
    rng = np.random.default_rng(seed)
    B, S, D = 3, 6, 4
    q = rng.normal(size=(B, S, D))
    k = rng.normal(size=(B, S, D))
    v = rng.normal(size=(B, S, D))
    valid_mask = np.array([
        [True, True, True, False, False, False],
        [True, True, True, True, True, False],
        [True, False, False, False, False, False],
    ])

    expanded = expand_key_mask(valid_mask)
    out, weights = masked_attention(q, k, v, valid_mask)
    pooled = masked_mean_pool(out, valid_mask)

    # Compare sequence 0 against unpadded run of length 3
    out_unpad, _ = masked_attention(q[0:1, :3, :], k[0:1, :3, :], v[0:1, :3, :], np.ones((1, 3), dtype=bool))
    pooled_unpad = masked_mean_pool(out_unpad, np.ones((1, 3), dtype=bool))

    pad_weight_max = max(
        float(np.max(weights[0, :3, 3:])),
        float(np.max(weights[1, :5, 5:])),
        float(np.max(weights[2, :1, 1:])),
    )
    row_sum_err = float(np.max(np.abs(np.sum(weights, axis=-1) - 1.0)))
    unpad_out_err = float(np.max(np.abs(out[0, :3, :] - out_unpad[0])))
    unpad_pool_err = float(np.max(np.abs(pooled[0] - pooled_unpad[0])))

    # Synthetic pooling check independent of attention
    h = np.array([
        [[1.0, 2.0], [3.0, 4.0], [100.0, 100.0], [100.0, 100.0]],
        [[5.0, 7.0], [100.0, 100.0], [100.0, 100.0], [100.0, 100.0]],
    ])
    m = np.array([
        [True, True, False, False],
        [True, False, False, False],
    ])
    p_syn = masked_mean_pool(h, m)
    p_expected = np.array([[2.0, 3.0], [5.0, 7.0]])
    syn_pool_err = float(np.max(np.abs(p_syn - p_expected)))

    return {
        "mask_shape": list(expanded.shape),
        "pad_weight_max": pad_weight_max,
        "row_sum_err": row_sum_err,
        "unpad_out_err": unpad_out_err,
        "unpad_pool_err": unpad_pool_err,
        "syn_pool_err": syn_pool_err,
        "has_nan": bool(np.isnan(out).any() or np.isnan(pooled).any()),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
