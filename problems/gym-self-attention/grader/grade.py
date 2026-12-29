import numpy as np


def _ref_attn(Q, K, V, causal=False):
    scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(Q.shape[-1])
    if causal:
        t = scores.shape[-1]
        scores = np.where(np.tril(np.ones((t, t), dtype=bool)), scores, -np.inf)
    s = scores - np.max(scores, axis=-1, keepdims=True)
    w = np.exp(s) / np.sum(np.exp(s), axis=-1, keepdims=True)
    return w @ V, w


def grade(payload: dict, seed: int = 501) -> dict:
    rng = np.random.default_rng(seed)
    Q = rng.normal(0.0, 1.0, size=(2, 5, 8))
    K = rng.normal(0.0, 1.0, size=(2, 5, 8))
    V = rng.normal(0.0, 1.0, size=(2, 5, 6))
    ef_out, ef_w = _ref_attn(Q, K, V, causal=False)
    ec_out, ec_w = _ref_attn(Q, K, V, causal=True)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    of = np.asarray(payload["out_full"], dtype=np.float64)
    wf = np.asarray(payload["w_full"], dtype=np.float64)
    full_ok = of.shape == ef_out.shape and np.allclose(of, ef_out, atol=1e-7) and np.allclose(wf.sum(-1), 1.0, atol=1e-8)
    add("full-attn", "Unmasked scaled dot-product attention", full_ok, f"max err {float(np.max(np.abs(of - ef_out))):.2e}" if of.shape == ef_out.shape else "shape mismatch")

    oc = np.asarray(payload["out_c"], dtype=np.float64)
    wc = np.asarray(payload["w_c"], dtype=np.float64)
    upper = np.triu(np.ones((5, 5), dtype=bool), k=1)
    causal_ok = oc.shape == ec_out.shape and np.allclose(oc, ec_out, atol=1e-7) and np.allclose(wc[:, upper], 0.0, atol=1e-8) and np.allclose(wc.sum(-1), 1.0, atol=1e-8)
    add("causal-mask", "Causal mask zeros future weights", causal_ok, "exact causal mask" if causal_ok else "future weight leakage or mismatch")

    fdiff = float(payload["future_diff"])
    add("no-future-leak", "Perturbing future K/V leaves past outputs unchanged", np.isfinite(fdiff) and fdiff < 1e-8, f"max diff {fdiff:.2e}")

    pad_ok = float(payload["pad_last_col_max"]) < 1e-8
    add("custom-mask", "Custom boolean mask zeroes masked positions", pad_ok, f"masked col max {payload['pad_last_col_max']:.2e}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
