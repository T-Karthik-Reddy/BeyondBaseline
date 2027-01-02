import json
import numpy as np
import solution


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / v.sum()


def run_extract(seed: int = 922):
    rng = np.random.default_rng(seed)

    # 1. Accept probability tests including zeros
    pt = np.array([0.4, 0.2, 0.1, 0.0, 0.3])
    pd = np.array([0.2, 0.5, 0.0, 0.0, 0.3])
    ap_vec = solution.accept_probability(pt, pd)
    ap_scalar = solution.accept_probability(0.15, 0.6)

    # 2. Residual distribution tests
    p_t = _normalize([0.5, 0.1, 0.25, 0.05, 0.1])
    p_d = _normalize([0.2, 0.4, 0.15, 0.15, 0.1])
    res_dist = solution.residual_distribution(p_t, p_d)
    res_same = solution.residual_distribution(p_t, p_t)

    # 3. Invalid inputs
    bad_raised = True
    for args in [
        (np.array([0.5, 0.5]), np.array([0.2, 0.3, 0.5])),
        (np.array([-0.1, 1.1]), np.array([0.5, 0.5])),
        (np.array([0.3, 0.3]), np.array([0.5, 0.5])),
    ]:
        try:
            solution.residual_distribution(*args)
            bad_raised = False
        except ValueError:
            pass

    # 4. Deterministic sequence verification scenarios
    V = 5
    K = 4
    tp = np.array([_normalize(rng.uniform(0.05, 1.0, size=V)) for _ in range(K + 1)])
    dp = np.array([_normalize(rng.uniform(0.05, 1.0, size=V)) for _ in range(K)])
    dt = np.array([1, 3, 0, 4], dtype=np.intp)

    # Scenario A: all accepted -> emits K + 1 tokens including bonus
    seq_all = solution.speculative_verify_sequence(
        tp, dp, dt, np.full(K, 0.0), np.array([0.2, 0.3, 0.4, 0.5, 0.65])
    )
    # Scenario B: immediate reject at position 0
    seq_rej0 = solution.speculative_verify_sequence(
        tp, dp, dt, np.array([0.999999, 0.0, 0.0, 0.0]), np.array([0.72, 0.1, 0.1, 0.1, 0.1])
    )
    # Scenario C: partial accept (mixed)
    u_acc_mix = rng.uniform(0.0, 1.0, size=K)
    u_res_mix = rng.uniform(0.0, 1.0, size=K + 1)
    seq_mix = solution.speculative_verify_sequence(tp, dp, dt, u_acc_mix, u_res_mix)

    # 5. Empirical distribution preservation test (10,000 deterministic single-step draws)
    n_sim = 10000
    counts = [0] * len(p_t)
    draft_draws = rng.choice(len(p_d), size=n_sim, p=p_d)
    u_a = rng.uniform(0.0, 1.0, size=n_sim)
    u_r = rng.uniform(0.0, 1.0, size=n_sim)
    tp1 = np.vstack([p_t, p_t])
    dp1 = p_d[None, :]
    for i in range(n_sim):
        emitted, _ = solution.speculative_verify_sequence(
            tp1, dp1, [int(draft_draws[i])], [float(u_a[i])], [float(u_r[i]), 0.5]
        )
        counts[int(emitted[0])] += 1

    return {
        "ap_vec": np.asarray(ap_vec, dtype=np.float64).tolist(),
        "ap_scalar": float(ap_scalar),
        "res_dist": np.asarray(res_dist, dtype=np.float64).tolist(),
        "res_same": np.asarray(res_same, dtype=np.float64).tolist(),
        "bad_raised": bool(bad_raised),
        "seq_all": [list(seq_all[0]), int(seq_all[1])],
        "seq_rej0": [list(seq_rej0[0]), int(seq_rej0[1])],
        "seq_mix": [list(seq_mix[0]), int(seq_mix[1])],
        "sim_counts": counts,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
