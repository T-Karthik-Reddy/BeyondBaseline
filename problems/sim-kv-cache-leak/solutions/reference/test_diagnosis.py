import numpy as np

from attention import apply_position_offset
from cache import KVCache
from decoder import RequestDecoder


def run_diagnosis():
    # 1. KV cache must stay bounded at max_len.
    cache = KVCache(max_len=4, head_dim=6)
    rng = np.random.default_rng(1)
    cache.append(rng.normal(size=(3, 6)), rng.normal(size=(3, 6)))
    k_all, v_all = cache.append(rng.normal(size=(4, 6)), rng.normal(size=(4, 6)))
    assert len(cache) == 4 and k_all.shape[0] == 4 and v_all.shape[0] == 4, (
        f"cache exceeded max_len=4: got {len(cache)}"
    )

    # 2. Positional offset must reflect start_pos instead of always starting at 0.
    x = np.zeros((1, 6), dtype=np.float64)
    p0 = apply_position_offset(x, start_pos=0)
    p3 = apply_position_offset(x, start_pos=3)
    assert not np.allclose(p0, p3), "apply_position_offset ignored start_pos"

    # 3. Separate decode() requests must not leak cache state from prior requests.
    d1 = RequestDecoder(max_len=16, dim=8, seed=7)
    d2 = RequestDecoder(max_len=16, dim=8, seed=7)
    d1.decode([1, 2, 3, 4], max_new_tokens=2)
    out_after = d1.decode([5, 6], max_new_tokens=2)
    out_fresh = d2.decode([5, 6], max_new_tokens=2)
    assert np.allclose(out_after["final_logits"], out_fresh["final_logits"]), (
        "KV cache leaked between requests"
    )
    assert out_after["cache_len"] == out_fresh["cache_len"], "cache length carried over between requests"


if __name__ == "__main__":
    run_diagnosis()
