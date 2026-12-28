import numpy as np


def grade(payload: dict, seed: int = 202) -> dict:
    z_ext = np.array([-1000.0, -50.0, -2.0, 0.0, 2.0, 50.0, 1000.0], dtype=np.float64)
    y_ext = np.array([0, 0, 0, 1, 1, 1, 0], dtype=np.float64)
    w_reg = np.array([1.5, -2.0, 0.5], dtype=np.float64)

    expected_sig = np.where(z_ext >= 0, 1.0 / (1.0 + np.exp(-np.abs(z_ext))), np.exp(-np.abs(z_ext)) / (1.0 + np.exp(-np.abs(z_ext))))
    expected_bce = float(np.mean(np.logaddexp(0.0, z_ext) - y_ext * z_ext))
    expected_bce_l2 = expected_bce + float((2.0 / (2.0 * len(z_ext))) * np.sum(w_reg ** 2))

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    s = np.asarray(payload["sig_ext"], dtype=np.float64)
    s_ok = s.shape == expected_sig.shape and np.all(np.isfinite(s)) and np.all((s >= 0) & (s <= 1)) and np.allclose(s, expected_sig, atol=1e-9)
    add("sigmoid-ext", "Stable sigmoid on ±1000", s_ok, "finite & exact" if s_ok else "overflow/mismatch detected")

    b_ext = float(payload["bce_ext"])
    add("bce-ext", "Logit-space BCE on extreme logits", np.isfinite(b_ext) and abs(b_ext - expected_bce) < 1e-7, f"got {b_ext:.4f}, expected {expected_bce:.4f}")

    b_l2 = float(payload["bce_l2"])
    add("bce-l2", "L2 regularization penalty", np.isfinite(b_l2) and abs(b_l2 - expected_bce_l2) < 1e-7, f"got {b_l2:.4f}, expected {expected_bce_l2:.4f}")

    acc = float(payload["acc"])
    shrink_ok = np.isfinite(payload["w_norm_reg"]) and payload["w_norm_reg"] < payload["w_norm_noreg"]
    add("fit-sep", "Trained classifier accuracy >= 95%", acc >= 0.95, f"accuracy {acc * 100:.1f}%")
    add("fit-l2", "L2 shrinks weight norm", shrink_ok, f"||w||_reg={payload['w_norm_reg']:.3f} vs ||w||_0={payload['w_norm_noreg']:.3f}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"accuracy": acc, "checks_passed": passed_count},
    }
