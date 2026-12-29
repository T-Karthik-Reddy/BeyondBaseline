import numpy as np


def full_causal_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    # TODO: full causal scaled dot-product attention for (T, D) inputs
    return np.zeros_like(V, dtype=np.float64)


def cached_step(
    q_t: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    cache: dict | None,
) -> tuple[np.ndarray, dict]:
    # TODO: append k_t/v_t to cache and attend q_t over full cached prefix
    return np.zeros_like(v_t, dtype=np.float64), {"k": k_t, "v": v_t}
