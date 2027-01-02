import numpy as np


def accept_probability(p_target, p_draft):
    is_scalar = np.ndim(p_target) == 0 and np.ndim(p_draft) == 0
    pt = np.asarray(p_target, dtype=np.float64)
    pd = np.asarray(p_draft, dtype=np.float64)
    if pt.shape != pd.shape:
        raise ValueError("p_target and p_draft must have the same shape")
    out = np.zeros_like(pt, dtype=np.float64)
    pos_d = pd > 0.0
    out[pos_d] = np.minimum(1.0, pt[pos_d] / pd[pos_d])
    zero_d_pos_t = (~pos_d) & (pt > 0.0)
    out[zero_d_pos_t] = 1.0
    return float(out) if is_scalar else out


def residual_distribution(p_target: np.ndarray, p_draft: np.ndarray) -> np.ndarray:
    pt = np.asarray(p_target, dtype=np.float64)
    pd = np.asarray(p_draft, dtype=np.float64)
    if pt.ndim != 1 or pd.ndim != 1 or pt.shape != pd.shape or pt.size == 0:
        raise ValueError("p_target and p_draft must be non-empty 1D arrays of equal shape")
    if np.any(pt < -1e-12) or np.any(pd < -1e-12):
        raise ValueError("Probabilities must be non-negative")
    if not (np.isclose(pt.sum(), 1.0, atol=1e-5) and np.isclose(pd.sum(), 1.0, atol=1e-5)):
        raise ValueError("Probabilities must sum to 1")
    diff = np.maximum(0.0, pt - pd)
    total = float(diff.sum())
    if total <= 1e-12:
        pt_clean = np.maximum(0.0, pt)
        return pt_clean / float(pt_clean.sum())
    return diff / total


def _sample_from_probs(probs: np.ndarray, u: float) -> int:
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, float(u), side="right"))
    return min(idx, len(probs) - 1)


def speculative_verify_sequence(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    draft_tokens: np.ndarray,
    u_accept: np.ndarray,
    u_residual: np.ndarray,
) -> tuple[list[int], int]:
    tp = np.asarray(target_probs, dtype=np.float64)
    dp = np.asarray(draft_probs, dtype=np.float64)
    dt = [int(t) for t in draft_tokens]
    ua = np.asarray(u_accept, dtype=np.float64)
    ur = np.asarray(u_residual, dtype=np.float64)

    K = len(dt)
    if dp.ndim != 2 or tp.ndim != 2:
        raise ValueError("target_probs and draft_probs must be 2D")
    if dp.shape[0] != K or tp.shape[0] != K + 1 or dp.shape[1] != tp.shape[1]:
        raise ValueError("Mismatched sequence or vocab dimensions")
    if ua.shape != (K,) or ur.shape != (K + 1,):
        raise ValueError("u_accept must have length K and u_residual length K + 1")

    emitted: list[int] = []
    num_accepted = 0
    for i in range(K):
        tok = dt[i]
        alpha = accept_probability(float(tp[i, tok]), float(dp[i, tok]))
        if float(ua[i]) < alpha:
            emitted.append(int(tok))
            num_accepted += 1
        else:
            res = residual_distribution(tp[i], dp[i])
            emitted.append(_sample_from_probs(res, float(ur[i])))
            return emitted, int(num_accepted)

    bonus = _sample_from_probs(tp[K], float(ur[K]))
    emitted.append(bonus)
    return emitted, int(num_accepted)
