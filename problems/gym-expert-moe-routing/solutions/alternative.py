import math
import numpy as np


def moe_route_and_combine(x, gate_logits, experts, top_k=2, capacity_factor=1.25):
    x = np.asarray(x, dtype=np.float64)
    gl = np.asarray(gate_logits, dtype=np.float64)
    if x.ndim != 2 or gl.ndim != 2:
        raise ValueError("must be 2D")
    T, D = x.shape
    if gl.shape[0] != T or gl.shape[1] != len(experts):
        raise ValueError("shape mismatch")
    E = len(experts)
    if not (1 <= top_k <= E) or capacity_factor <= 0:
        raise ValueError("invalid routing hyperparameters")

    # Row-wise stabilized softmax
    z = gl - gl.max(axis=1, keepdims=True)
    e_z = np.exp(z)
    probs = e_z / e_z.sum(axis=1, keepdims=True)

    # Select top-k per token with deterministic tie-breaking via lexsort on (-prob, idx)
    selected = np.empty((T, top_k), dtype=np.intp)
    weights = np.empty((T, top_k), dtype=np.float64)
    for t in range(T):
        order = np.lexsort((np.arange(E, dtype=np.intp), -probs[t]))[:top_k]
        selected[t] = order
        w = probs[t, order]
        s = float(w.sum())
        weights[t] = w / s if s > 0.0 else np.full(top_k, 1.0 / top_k)

    # Aux loss via plain Python counts
    counts_pre = [0] * E
    for t in range(T):
        for r in range(top_k):
            counts_pre[int(selected[t, r])] += 1
    f = np.array([c / (T * top_k) for c in counts_pre], dtype=np.float64) if T > 0 else np.zeros(E)
    P = probs.mean(axis=0) if T > 0 else np.zeros(E)
    aux_loss = float(E * np.dot(f, P))

    cap = max(1, int(math.ceil(capacity_factor * T * top_k / E)))
    assigned = {e: [] for e in range(E)}
    dropped = 0
    for t in range(T):
        for r in range(top_k):
            e = int(selected[t, r])
            if len(assigned[e]) < cap:
                assigned[e].append((t, float(weights[t, r])))
            else:
                dropped += 1

    out = np.zeros((T, D), dtype=np.float64)
    expert_counts = np.zeros(E, dtype=np.intp)
    for e, items in assigned.items():
        if not items:
            continue
        idxs = [it[0] for it in items]
        ws = np.array([it[1] for it in items], dtype=np.float64)[:, None]
        y_e = np.asarray(experts[e](x[np.asarray(idxs, dtype=np.intp)]), dtype=np.float64)
        for j, t in enumerate(idxs):
            out[t] += y_e[j] * ws[j, 0]
        expert_counts[e] = len(items)

    return {
        "output": out,
        "aux_loss": aux_loss,
        "dropped_count": int(dropped),
        "capacity": int(cap),
        "expert_counts": expert_counts,
    }
