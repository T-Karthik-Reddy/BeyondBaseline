import numpy as np


def accept_probability(p_target, p_draft):
    scalar = np.ndim(p_target) == 0 and np.ndim(p_draft) == 0
    pt = np.atleast_1d(np.asarray(p_target, dtype=np.float64))
    pd = np.atleast_1d(np.asarray(p_draft, dtype=np.float64))
    if pt.shape != pd.shape:
        raise ValueError("shape mismatch")
    ratio = np.divide(pt, pd, out=np.where(pt > 0.0, 1.0, 0.0), where=pd > 0.0)
    res = np.clip(ratio, 0.0, 1.0)
    return float(res[0]) if scalar else res


def residual_distribution(p_target: np.ndarray, p_draft: np.ndarray) -> np.ndarray:
    pt = np.asarray(p_target, dtype=np.float64)
    pd = np.asarray(p_draft, dtype=np.float64)
    if pt.ndim != 1 or pd.ndim != 1 or pt.shape != pd.shape or pt.size == 0:
        raise ValueError("invalid shape")
    if np.any(pt < -1e-12) or np.any(pd < -1e-12):
        raise ValueError("negative probability")
    if abs(float(pt.sum()) - 1.0) > 1e-5 or abs(float(pd.sum()) - 1.0) > 1e-5:
        raise ValueError("must sum to 1")
    r = np.where(pt > pd, pt - pd, 0.0)
    s = float(np.sum(r))
    if s <= 1e-12:
        p = np.clip(pt, 0.0, None)
        return p / float(np.sum(p))
    return r / s


def _inv_cdf(probs, u):
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += float(p)
        if float(u) < acc:
            return int(idx)
    return int(len(probs) - 1)


def speculative_verify_sequence(target_probs, draft_probs, draft_tokens, u_accept, u_residual):
    tp = np.asarray(target_probs, dtype=np.float64)
    dp = np.asarray(draft_probs, dtype=np.float64)
    K = len(draft_tokens)
    if dp.shape[0] != K or tp.shape[0] != K + 1 or dp.shape[1] != tp.shape[1]:
        raise ValueError("shape mismatch")
    if len(u_accept) != K or len(u_residual) != K + 1:
        raise ValueError("uniform array shape mismatch")
    out = []
    for i in range(K):
        t = int(draft_tokens[i])
        if float(u_accept[i]) < accept_probability(tp[i, t], dp[i, t]):
            out.append(t)
        else:
            r = residual_distribution(tp[i], dp[i])
            out.append(_inv_cdf(r, u_residual[i]))
            return out, i
    out.append(_inv_cdf(tp[K], u_residual[K]))
    return out, K
