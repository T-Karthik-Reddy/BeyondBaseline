import numpy as np


def _arr(val):
    try:
        return np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros(0)


def _check_qr(M, Q, R, orth_tol=1e-10, rec_tol=1e-10):
    m, n = M.shape
    if Q.shape != (m, n) or R.shape != (n, n):
        return False, "shape mismatch"
    rec_err = float(np.linalg.norm(M - Q @ R))
    orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(n)))
    tri_err = float(np.linalg.norm(np.tril(R, -1)))
    diag_ok = bool(np.all(np.diag(R) >= -1e-12))
    ok = rec_err < rec_tol and orth_err < orth_tol and tri_err < 1e-10 and diag_ok
    return ok, f"rec={rec_err:.2e}, orth={orth_err:.2e}, tri={tri_err:.2e}, diag_pos={diag_ok}"


def grade(payload: dict, seed: int = 925) -> dict:
    rng = np.random.default_rng(seed)

    A = rng.normal(size=(12, 6))
    b = rng.normal(size=(12,))
    x_want = np.linalg.lstsq(A, b, rcond=None)[0]

    t = np.linspace(0.0, 1.0, 14)
    V = np.vander(t, N=6, increasing=True)
    bv = np.sin(2.0 * np.pi * t) + 0.01 * rng.normal(size=t.shape)
    xv_want = np.linalg.lstsq(V, bv, rcond=None)[0]

    R_test = np.triu(rng.normal(size=(5, 5)))
    np.fill_diagonal(R_test, np.array([2.5, -1.8, 3.2, 0.9, 4.1]))
    y_test = rng.normal(size=(5,))
    x_bs_want = np.linalg.solve(R_test, y_test)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    ok1, msg1 = _check_qr(A, _arr(payload.get("Q")), _arr(payload.get("R")))
    add("qr_rect", "Tall rectangular QR: orthonormal Q, upper-triangular R, ||A-QR|| < 1e-10", ok1, msg1)

    ok2, msg2 = _check_qr(V, _arr(payload.get("Qv")), _arr(payload.get("Rv")))
    add("qr_ill_cond", "Ill-conditioned Vandermonde matrix maintains orthogonality < 1e-10", ok2, msg2)

    x_bs = _arr(payload.get("x_bs"))
    add("back_sub", "back_substitution solves R @ x = y exactly",
        x_bs.shape == x_bs_want.shape and bool(np.allclose(x_bs, x_bs_want, atol=1e-10, rtol=1e-10)),
        "checked (5, 5) upper-triangular solve")

    x_ls = _arr(payload.get("x_ls"))
    res_orth = float(np.linalg.norm(A.T @ (A @ x_ls - b))) if x_ls.shape == x_want.shape else 1.0
    add("lstsq_rect", "qr_least_squares matches lstsq with orthogonal residual",
        x_ls.shape == x_want.shape and bool(np.allclose(x_ls, x_want, atol=1e-9, rtol=1e-9)) and res_orth < 1e-9,
        f"normal-eq residual={res_orth:.2e}")

    xv = _arr(payload.get("xv"))
    add("lstsq_vander", "qr_least_squares accurate on ill-conditioned Vandermonde fit",
        xv.shape == xv_want.shape and bool(np.allclose(xv, xv_want, atol=1e-8, rtol=1e-7)),
        "compared against np.linalg.lstsq")

    add("hygiene", "Input A unchanged; rank-deficient, wide, and singular inputs raise ValueError",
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
