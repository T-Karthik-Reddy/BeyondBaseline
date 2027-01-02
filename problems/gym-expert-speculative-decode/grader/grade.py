import numpy as np


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / v.sum()


def _arr(val):
    try:
        return np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros(0)


def _close(got, want, atol=1e-8):
    g = _arr(got)
    return g.shape == np.shape(want) and bool(np.allclose(g, want, atol=atol, rtol=0))


def _ref_res(pt, pd):
    d = np.maximum(0.0, pt - pd)
    s = d.sum()
    return pt / pt.sum() if s <= 1e-12 else d / s


def _ref_sample(probs, u):
    idx = int(np.searchsorted(np.cumsum(probs), u, side="right"))
    return min(idx, len(probs) - 1)


def _ref_verify(tp, dp, dt, ua, ur):
    out = []
    for i, t in enumerate(dt):
        t = int(t)
        a = 1.0 if dp[i, t] == 0.0 and tp[i, t] > 0.0 else (0.0 if dp[i, t] == 0.0 else min(1.0, tp[i, t] / dp[i, t]))
        if ua[i] < a:
            out.append(t)
        else:
            out.append(_ref_sample(_ref_res(tp[i], dp[i]), ur[i]))
            return out, i
    out.append(_ref_sample(tp[len(dt)], ur[len(dt)]))
    return out, len(dt)


def grade(payload: dict, seed: int = 922) -> dict:
    rng = np.random.default_rng(seed)

    ap_want = np.array([1.0, 0.4, 1.0, 0.0, 1.0])
    p_t = _normalize([0.5, 0.1, 0.25, 0.05, 0.1])
    p_d = _normalize([0.2, 0.4, 0.15, 0.15, 0.1])
    res_want = _ref_res(p_t, p_d)

    V, K = 5, 4
    tp = np.array([_normalize(rng.uniform(0.05, 1.0, size=V)) for _ in range(K + 1)])
    dp = np.array([_normalize(rng.uniform(0.05, 1.0, size=V)) for _ in range(K)])
    dt = np.array([1, 3, 0, 4], dtype=np.intp)

    want_all = _ref_verify(tp, dp, dt, np.full(K, 0.0), np.array([0.2, 0.3, 0.4, 0.5, 0.65]))
    want_rej0 = _ref_verify(tp, dp, dt, np.array([0.999999, 0.0, 0.0, 0.0]), np.array([0.72, 0.1, 0.1, 0.1, 0.1]))
    u_acc_mix = rng.uniform(0.0, 1.0, size=K)
    u_res_mix = rng.uniform(0.0, 1.0, size=K + 1)
    want_mix = _ref_verify(tp, dp, dt, u_acc_mix, u_res_mix)

    # Exact marginal check using student's accept_prob & residual
    ap_got = _arr(payload.get("ap_vec"))
    res_got = _arr(payload.get("res_dist"))
    sim_counts = _arr(payload.get("sim_counts"))
    sim_freq = sim_counts / sim_counts.sum() if sim_counts.sum() > 0 else np.zeros_like(p_t)
    tv_err = float(0.5 * np.abs(sim_freq - p_t).sum()) if sim_freq.shape == p_t.shape else 1.0

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("accept_prob", "accept_probability matches exact ratio including zero edge cases",
        _close(ap_got, ap_want) and _close(payload.get("ap_scalar"), 0.25),
        f"got {payload.get('ap_vec')}")
    add("residual", "residual_distribution matches normalize(max(0, p_target - p_draft))",
        _close(res_got, res_want) and abs(float(res_got.sum()) - 1.0) < 1e-8 if res_got.shape == res_want.shape else False,
        f"residual sum checked")
    add("residual_same", "Identical distributions return normalized p_target safely",
        _close(payload.get("res_same"), p_t),
        "checked p_target == p_draft")
    add("validation", "Invalid distributions raise ValueError",
        payload.get("bad_raised") is True,
        f"bad_raised={payload.get('bad_raised')}")
    add("seq_all", "Full acceptance emits all K draft tokens plus bonus token",
        payload.get("seq_all") == [list(want_all[0]), int(want_all[1])],
        f"got {payload.get('seq_all')}, want {list(want_all)}")
    add("seq_rej0", "Immediate rejection emits residual replacement and stops",
        payload.get("seq_rej0") == [list(want_rej0[0]), int(want_rej0[1])],
        f"got {payload.get('seq_rej0')}, want {list(want_rej0)}")
    add("seq_mix", "Partial acceptance stops at first rejection",
        payload.get("seq_mix") == [list(want_mix[0]), int(want_mix[1])],
        f"got {payload.get('seq_mix')}, want {list(want_mix)}")
    add("distribution", "10,000 draws preserve target distribution (TV < 0.02)",
        tv_err < 0.02,
        f"total variation distance = {tv_err:.4f}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks), "tv_distance": round(tv_err, 5)},
    }
