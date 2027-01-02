import json

import numpy as np

from attention import apply_position_offset, cached_attention
from cache import KVCache
from decoder import RequestDecoder


def run_extract(seed: int = 902):
    rng = np.random.default_rng(seed)

    # 1. Bounded KV cache test.
    max_len = 5 + (seed % 3)
    cache = KVCache(max_len=max_len, head_dim=8)
    k1, v1 = rng.normal(size=(4, 8)), rng.normal(size=(4, 8))
    k2, v2 = rng.normal(size=(6, 8)), rng.normal(size=(6, 8))
    cache.append(k1, v1)
    k_all, v_all = cache.append(k2, v2)
    expected_tail = np.concatenate([k1, k2], axis=0)[-max_len:]
    cache_bounded = bool(len(cache) == max_len and k_all.shape[0] == max_len and v_all.shape[0] == max_len)
    cache_keeps_recent = bool(k_all.shape == expected_tail.shape and np.allclose(k_all, expected_tail))

    # 2. Positional offset test (cached token-by-token matches full prefill).
    x = rng.normal(size=(4, 8))
    p0 = apply_position_offset(x[:1], start_pos=0)
    p3 = apply_position_offset(x[:1], start_pos=3)
    pos_changes = bool(not np.allclose(p0, p3, atol=1e-6))

    q, k, v = rng.normal(size=(4, 8)), rng.normal(size=(4, 8)), rng.normal(size=(4, 8))
    c_full = KVCache(max_len=16, head_dim=8)
    out_full = cached_attention(q, k, v, c_full)

    c_step = KVCache(max_len=16, head_dim=8)
    step_outs = [cached_attention(q[i : i + 1], k[i : i + 1], v[i : i + 1], c_step) for i in range(4)]
    out_step = np.concatenate(step_outs, axis=0)
    step_matches_prefill = bool(np.allclose(out_full, out_step, atol=1e-9))

    # 3. Request isolation test.
    d_reused = RequestDecoder(max_len=16, dim=8, seed=seed)
    d_fresh = RequestDecoder(max_len=16, dim=8, seed=seed)
    d_reused.decode([2, 4, 6, 8], max_new_tokens=3)
    r_after = d_reused.decode([1, 3, 5], max_new_tokens=2)
    r_fresh = d_fresh.decode([1, 3, 5], max_new_tokens=2)
    logits_diff = float(np.max(np.abs(r_after["final_logits"] - r_fresh["final_logits"])))
    isolated_len = bool(r_after["cache_len"] == r_fresh["cache_len"])

    # 4. Decoder respects max_len on long prompts.
    d_long = RequestDecoder(max_len=max_len, dim=8, seed=seed)
    r_long = d_long.decode([1, 2, 3, 4, 5, 6, 7], max_new_tokens=4)
    long_bounded = bool(r_long["cache_len"] <= max_len)

    return {
        "cache_bounded": cache_bounded,
        "cache_keeps_recent": cache_keeps_recent,
        "pos_changes": pos_changes,
        "step_matches_prefill": step_matches_prefill,
        "logits_diff": logits_diff,
        "isolated_len": isolated_len,
        "long_bounded": long_bounded,
        "long_cache_len": r_long["cache_len"],
        "max_len": max_len,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
