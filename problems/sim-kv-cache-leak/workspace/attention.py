import numpy as np


def apply_position_offset(x: np.ndarray, start_pos: int) -> np.ndarray:
    """Add sinusoidal positional encoding starting at start_pos."""
    x = np.asarray(x, dtype=np.float64)
    seq_len, dim = x.shape
    # BUG: ignores start_pos and always starts positional encoding from 0.
    positions = np.arange(0, seq_len, dtype=np.float64)[:, None]
    div_idx = np.arange(0, dim, dtype=np.float64)[None, :]
    angle = positions / (10000.0 ** (2.0 * (div_idx // 2) / max(dim, 1)))
    pe = np.where(div_idx % 2 == 0, np.sin(angle), np.cos(angle))
    return x + 0.25 * pe


def cached_attention(q_new: np.ndarray, k_new: np.ndarray, v_new: np.ndarray, cache) -> np.ndarray:
    """Compute causal self-attention over cached + new keys/values."""
    start_pos = cache.total_seen
    q_pos = apply_position_offset(q_new, start_pos)
    k_pos = apply_position_offset(k_new, start_pos)
    k_all, v_all = cache.append(k_pos, v_new)

    dim = q_pos.shape[-1]
    scores = (q_pos @ k_all.T) / np.sqrt(float(dim))

    # Build causal mask for the newly appended queries against k_all.
    t_all = k_all.shape[0]
    t_new = q_pos.shape[0]
    past = t_all - t_new
    row = np.arange(t_new)[:, None] + past
    col = np.arange(t_all)[None, :]
    scores = np.where(col <= row, scores, -1e9)

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)
    return weights @ v_all
