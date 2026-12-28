import numpy as np


def _ref_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def _ref_ce(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    s = x - np.max(x, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(s), axis=-1))
    return float(np.mean(lse - s[np.arange(x.shape[0]), y]))


def grade(payload: dict, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    z_1d = np.array([1.2, -0.4, 2.7, 0.0], dtype=np.float64)
    z_batch = rng.normal(0, 2.0, size=(8, 5))
    y_batch = rng.integers(0, 5, size=(8,))
    z_extreme = np.array([
        [1000.0, 1001.0, 999.0, 500.0],
        [-1000.0, -999.5, -1002.0, -999.0],
        [1200.0, -1200.0, 0.0, 1199.0],
    ], dtype=np.float64)
    y_extreme = np.array([1, 2, 1], dtype=np.int64)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    # 1. 1D softmax
    s1 = np.asarray(payload["s_1d"], dtype=np.float64)
    e1 = _ref_softmax(z_1d)
    ok1 = s1.shape == e1.shape and np.all(np.isfinite(s1)) and np.allclose(s1, e1, atol=1e-9)
    add("softmax-1d", "1D softmax accuracy", ok1, f"max err {float(np.max(np.abs(s1 - e1))):.2e}" if s1.shape == e1.shape else f"shape {s1.shape} != {e1.shape}")

    # 2. Row sum & shift invariance
    sb = np.asarray(payload["s_batch"], dtype=np.float64)
    ss = np.asarray(payload["s_shift"], dtype=np.float64)
    eb = _ref_softmax(z_batch)
    row_ok = sb.shape == eb.shape and np.allclose(np.sum(sb, axis=-1), 1.0, atol=1e-9) and np.allclose(sb, eb, atol=1e-9)
    shift_ok = ss.shape == sb.shape and np.all(np.isfinite(ss)) and np.allclose(sb, ss, atol=1e-9)
    add("softmax-shift", "Batch softmax & shift invariance", row_ok and shift_ok, f"shift max diff {float(np.max(np.abs(sb - ss))):.2e}" if ss.shape == sb.shape else "shape mismatch")

    # 3. Extreme logits stability
    se = np.asarray(payload["s_extreme"], dtype=np.float64)
    ee = _ref_softmax(z_extreme)
    ext_ok = se.shape == ee.shape and np.all(np.isfinite(se)) and np.allclose(se, ee, atol=1e-9)
    add("softmax-extreme", "Extreme logits (±1200) stability", ext_ok, "finite & exact" if ext_ok else "overflow/NaN or mismatch detected")

    # 4. Cross-entropy batch loss
    lb = float(payload["loss_batch"])
    eb_loss = _ref_ce(z_batch, y_batch)
    lb_ok = np.isfinite(lb) and abs(lb - eb_loss) < 1e-8
    add("ce-batch", "Cross-entropy loss (batch)", lb_ok, f"got {lb:.6f}, expected {eb_loss:.6f}")

    # 5. Cross-entropy extreme loss (catches naive log(0))
    le = float(payload["loss_extreme"])
    ee_loss = _ref_ce(z_extreme, y_extreme)
    le_ok = np.isfinite(le) and abs(le - ee_loss) < 1e-7
    add("ce-extreme", "Cross-entropy loss (extreme logits)", le_ok, f"got {le:.4f}, expected {ee_loss:.4f}")

    # 6. Analytical gradient vs finite differences
    ga = np.asarray(payload["grad_analytical"], dtype=np.float64)
    gn = np.asarray(payload["grad_numeric"], dtype=np.float64)
    ge = np.asarray(payload["grad_extreme"], dtype=np.float64)
    g_err = float(np.max(np.abs(ga - gn))) if ga.shape == gn.shape else float("inf")
    g_ok = ga.shape == (4, 3) and np.all(np.isfinite(ga)) and np.all(np.isfinite(ge)) and g_err < 1e-5
    add("ce-grad", "Gradient check (finite differences)", g_ok, f"max diff {g_err:.2e}" if np.isfinite(g_err) else "gradient mismatch or NaN")

    passed_count = sum(1 for c in checks if c["passed"])
    all_passed = passed_count == len(checks)
    return {
        "passed": all_passed,
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count, "checks_total": len(checks)},
    }
