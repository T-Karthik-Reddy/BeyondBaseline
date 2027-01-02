import numpy as np


def _arr(val):
    try:
        return np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros(0)


def _close(got, want, atol=1e-8, rtol=1e-7):
    g = _arr(got)
    return g.shape == np.shape(want) and bool(np.allclose(g, want, atol=atol, rtol=rtol))


def _fd_grads(x, W, A, B, alpha, gy, eps=1e-6):
    r, d_in = A.shape
    d_out, _ = B.shape
    scale = alpha / r

    def loss(Am, Bm):
        y = x @ W.T + scale * ((x @ Am.T) @ Bm.T)
        return float(np.sum(y * gy))

    gA = np.zeros_like(A)
    for i in range(r):
        for j in range(d_in):
            Ap = A.copy()
            Am = A.copy()
            Ap[i, j] += eps
            Am[i, j] -= eps
            gA[i, j] = (loss(Ap, B) - loss(Am, B)) / (2 * eps)

    gB = np.zeros_like(B)
    for i in range(d_out):
        for j in range(r):
            Bp = B.copy()
            Bm = B.copy()
            Bp[i, j] += eps
            Bm[i, j] -= eps
            gB[i, j] = (loss(A, Bp) - loss(A, Bm)) / (2 * eps)

    return gA, gB


def grade(payload: dict, seed: int = 921) -> dict:
    rng = np.random.default_rng(seed)

    x2 = rng.normal(size=(6, 10))
    W = rng.normal(size=(8, 10))
    A = rng.normal(scale=0.3, size=(3, 10))
    B = rng.normal(scale=0.3, size=(8, 3))
    alpha = 6.0
    y2_want = x2 @ W.T + (alpha / 3.0) * ((x2 @ A.T) @ B.T)
    gy2 = rng.normal(size=(6, 8))
    gA2_fd, gB2_fd = _fd_grads(x2, W, A, B, alpha, gy2)
    Wm_want = W + (alpha / 3.0) * (B @ A)

    x3 = rng.normal(size=(2, 5, 10))
    y3_want = x3 @ W.T + (alpha / 3.0) * ((x3 @ A.T) @ B.T)
    gy3 = rng.normal(size=(2, 5, 8))
    gA3_fd, gB3_fd = _fd_grads(x3, W, A, B, alpha, gy3)

    B_zero = np.zeros_like(B)
    gA_zero_want = np.zeros_like(A)
    gB_zero_want = (alpha / 3.0) * (gy2.T @ (x2 @ A.T))

    A1 = rng.normal(scale=0.2, size=(1, 10))
    B1 = rng.normal(scale=0.2, size=(8, 1))
    y_r1_want = x2 @ W.T + (4.0 / 1.0) * ((x2 @ A1.T) @ B1.T)
    gA_r1_fd, gB_r1_fd = _fd_grads(x2, W, A1, B1, 4.0, gy2)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("fwd_2d", "2D LoRA forward pass matches reference",
        _close(payload.get("y2"), y2_want, atol=1e-10),
        "checked (6, 10) -> (6, 8) output")
    add("fwd_3d", "3D LoRA forward pass supports leading batch/seq dims",
        _close(payload.get("y3"), y3_want, atol=1e-10),
        "checked (2, 5, 10) -> (2, 5, 8) output")
    add("grad_2d", "Analytical gradients match central finite differences (2D)",
        _close(payload.get("gA2"), gA2_fd, atol=1e-7, rtol=1e-6)
        and _close(payload.get("gB2"), gB2_fd, atol=1e-7, rtol=1e-6),
        "compared grad_A and grad_B against finite differences")
    add("grad_3d", "Analytical gradients match central finite differences (3D)",
        _close(payload.get("gA3"), gA3_fd, atol=1e-7, rtol=1e-6)
        and _close(payload.get("gB3"), gB3_fd, atol=1e-7, rtol=1e-6),
        "compared 3D grad_A and grad_B against finite differences")
    add("merge", "Lossless weight merge matches forward pass",
        _close(payload.get("Wm"), Wm_want, atol=1e-10)
        and _close(x2 @ _arr(payload.get("Wm")).T, y2_want, atol=1e-10) if _arr(payload.get("Wm")).shape == Wm_want.shape else False,
        "checked W_merged and x @ W_merged.T")
    add("zero_init", "Zero-initialized B yields zero delta, zero grad_A, exact grad_B",
        _close(payload.get("y_zero"), x2 @ W.T, atol=1e-10)
        and _close(payload.get("gA_zero"), gA_zero_want, atol=1e-10)
        and _close(payload.get("gB_zero"), gB_zero_want, atol=1e-10)
        and float(np.linalg.norm(gB_zero_want)) > 1e-3,
        "verified step-0 LoRA initialization asymmetry")
    add("rank_one", "Rank-1 adapters preserve 2D shapes and exact gradients",
        _close(payload.get("y_r1"), y_r1_want, atol=1e-10)
        and _close(payload.get("gA_r1"), gA_r1_fd, atol=1e-7, rtol=1e-6)
        and _close(payload.get("gB_r1"), gB_r1_fd, atol=1e-7, rtol=1e-6),
        "checked r=1 forward and backward")
    add("hygiene", "Inputs left unchanged and invalid shapes/rank raise ValueError",
        payload.get("unchanged") is True and payload.get("bad_raised") is True,
        f"unchanged={payload.get('unchanged')}, bad_raised={payload.get('bad_raised')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
