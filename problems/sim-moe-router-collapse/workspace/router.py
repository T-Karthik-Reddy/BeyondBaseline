import numpy as np


def softmax_experts(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_aux_loss(router_probs: np.ndarray, selected_indices: np.ndarray, n_experts: int) -> float:
    """Switch-style load-balancing auxiliary loss: n_experts * sum(f_i * P_i)."""
    router_probs = np.asarray(router_probs, dtype=np.float64)
    n_tokens = router_probs.shape[0]
    p_mean = router_probs.mean(axis=0)
    flat_idx = np.asarray(selected_indices, dtype=np.int64).reshape(-1)
    counts = np.bincount(flat_idx, minlength=n_experts).astype(np.float64)
    f_frac = counts / max(float(flat_idx.size), 1.0)
    return float(n_experts * np.sum(f_frac * p_mean))


def total_loss(
    task_loss: float,
    router_probs: np.ndarray,
    selected_indices: np.ndarray,
    n_experts: int,
    aux_weight: float = 0.01,
) -> float:
    """Combine task loss with weighted load-balancing auxiliary loss."""
    _aux = compute_aux_loss(router_probs, selected_indices, n_experts)
    # BUG: load-balancing auxiliary loss is ignored completely.
    return float(task_loss)
