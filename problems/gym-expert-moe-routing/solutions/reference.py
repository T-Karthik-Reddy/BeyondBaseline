import math
import numpy as np


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def moe_route_and_combine(
    x: np.ndarray,
    gate_logits: np.ndarray,
    experts: list,
    top_k: int = 2,
    capacity_factor: float = 1.25,
) -> dict:
    x = np.asarray(x, dtype=np.float64)
    logits = np.asarray(gate_logits, dtype=np.float64)
    if x.ndim != 2 or logits.ndim != 2:
        raise ValueError("x and gate_logits must be 2D arrays")
    T, D = x.shape
    T_g, E = logits.shape
    if T != T_g or len(experts) != E:
        raise ValueError("Mismatched token count or expert count")
    if top_k < 1 or top_k > E:
        raise ValueError("top_k must satisfy 1 <= top_k <= E")
    if capacity_factor <= 0:
        raise ValueError("capacity_factor must be > 0")

    probs = _stable_softmax(logits)  # (T, E)

    # Stable descending argsort: ties broken by smaller expert index
    top_indices = np.argsort(-probs, axis=-1, kind="stable")[:, :top_k].astype(np.intp)
    row_idx = np.arange(T, dtype=np.intp)[:, None]
    top_probs = probs[row_idx, top_indices]
    denom = np.sum(top_probs, axis=-1, keepdims=True)
    top_weights = np.where(denom > 0.0, top_probs / denom, 1.0 / top_k)

    # Switch-Transformer load-balancing aux loss (pre-capacity selections)
    pre_counts = np.bincount(top_indices.ravel().astype(np.intp), minlength=E).astype(np.float64)
    f = pre_counts / float(T * top_k) if T > 0 else np.zeros(E, dtype=np.float64)
    P = np.mean(probs, axis=0) if T > 0 else np.zeros(E, dtype=np.float64)
    aux_loss = float(E * np.sum(f * P))

    capacity = max(1, int(math.ceil(capacity_factor * T * top_k / E)))

    buckets_tok: list[list[int]] = [[] for _ in range(E)]
    buckets_w: list[list[float]] = [[] for _ in range(E)]
    dropped_count = 0

    for t in range(T):
        for r in range(top_k):
            e = int(top_indices[t, r])
            if len(buckets_tok[e]) < capacity:
                buckets_tok[e].append(t)
                buckets_w[e].append(float(top_weights[t, r]))
            else:
                dropped_count += 1

    output = np.zeros((T, D), dtype=np.float64)
    expert_counts = np.zeros(E, dtype=np.intp)
    for e in range(E):
        if not buckets_tok[e]:
            continue
        tok_idx = np.asarray(buckets_tok[e], dtype=np.intp)
        weights = np.asarray(buckets_w[e], dtype=np.float64)[:, None]
        expert_out = np.asarray(experts[e](x[tok_idx]), dtype=np.float64)
        np.add.at(output, tok_idx, expert_out * weights)
        expert_counts[e] = len(buckets_tok[e])

    return {
        "output": output,
        "aux_loss": aux_loss,
        "dropped_count": int(dropped_count),
        "capacity": int(capacity),
        "expert_counts": expert_counts,
    }
