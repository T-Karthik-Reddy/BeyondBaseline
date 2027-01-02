import numpy as np


def grade(payload: dict, seed: int = 404) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(6, 3))
    y = rng.normal(0.0, 1.0, size=(6, 2))
    W1 = rng.normal(0.0, 0.5, size=(3, 4))
    b1 = rng.normal(0.0, 0.2, size=(4,))
    W2 = rng.normal(0.0, 0.5, size=(4, 2))
    b2 = rng.normal(0.0, 0.2, size=(2,))
    expected_yh = np.tanh(X @ W1 + b1) @ W2 + b2
    expected_loss = float(np.mean((expected_yh - y) ** 2))

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    yh = np.asarray(payload["y_hat"], dtype=np.float64)
    fwd_ok = yh.shape == expected_yh.shape and np.allclose(yh, expected_yh, atol=1e-8) and abs(payload["loss0"] - expected_loss) < 1e-8
    add("forward", "Forward pass & MSE loss", fwd_ok, f"loss0={payload['loss0']:.5f} (ref {expected_loss:.5f})")

    max_err = 0.0
    grad_ok = True
    for k in ("dW1", "db1", "dW2", "db2"):
        ga = np.asarray(payload["grads"][k], dtype=np.float64)
        gn = np.asarray(payload["num_grads"][k], dtype=np.float64)
        if ga.shape != gn.shape or not np.all(np.isfinite(ga)):
            grad_ok = False
            max_err = float("inf")
        else:
            err = float(np.max(np.abs(ga - gn)))
            max_err = max(max_err, err)
            if err >= 1e-5:
                grad_ok = False
    add("grad-check", "Finite-difference gradient check (all 4 params)", grad_ok, f"max diff {max_err:.2e}")

    drop_ok = np.isfinite(payload["loss_end"]) and payload["loss_end"] < 0.65 * max(expected_loss, 1e-9)
    add("overfit", "40-step training cuts batch loss > 35%", drop_ok, f"{expected_loss:.4f} -> {payload['loss_end']:.4f}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count, "loss_end": float(payload["loss_end"])},
    }
