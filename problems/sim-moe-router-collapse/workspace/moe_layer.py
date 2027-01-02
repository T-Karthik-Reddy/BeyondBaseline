import numpy as np

from dispatch import top_k_weights
from experts import ExpertFFN
from router import softmax_experts


class MoELayer:
    """Top-k Mixture-of-Experts layer with per-expert token capacity and residual path."""

    def __init__(self, dim: int = 8, hidden_dim: int = 16, n_experts: int = 4, top_k: int = 2, seed: int = 903):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = rng.normal(0.0, np.sqrt(1.0 / dim), size=(dim, n_experts))
        self.experts = [ExpertFFN(dim, hidden_dim, seed=seed + 10 + i) for i in range(n_experts)]

    def forward(self, x: np.ndarray, capacity_factor: float = 1.0) -> dict:
        x = np.asarray(x, dtype=np.float64)
        n_tokens = x.shape[0]
        logits = x @ self.gate
        probs = softmax_experts(logits)
        indices, weights = top_k_weights(probs, self.top_k)

        capacity = max(1, int(np.ceil(capacity_factor * n_tokens * self.top_k / self.n_experts)))
        used = np.zeros(self.n_experts, dtype=np.int64)
        expert_out = np.zeros_like(x)
        dropped_mask = np.ones(n_tokens, dtype=bool)

        for t in range(n_tokens):
            for slot in range(self.top_k):
                e = int(indices[t, slot])
                w = float(weights[t, slot])
                if used[e] < capacity:
                    used[e] += 1
                    expert_out[t] += w * self.experts[e].forward(x[t : t + 1])[0]
                    dropped_mask[t] = False

        # BUG: dropped tokens lose their residual connection and become zero vectors.
        out = x + expert_out
        out[dropped_mask] = 0.0
        return {
            "output": out,
            "probs": probs,
            "indices": indices,
            "weights": weights,
            "dropped_count": int(dropped_mask.sum()),
        }
