import numpy as np


def _expected_forward(seed: int = 202):
    rng = np.random.default_rng(seed)
    _ = rng.normal(2.0, 3.0, size=(4, 6))  # match extract rng draws
    x_e2e = rng.normal(0.0, 1.5, size=(6, 4))
    w1 = rng.normal(0.0, 0.3, size=(4, 4))
    b1 = rng.normal(0.0, 0.1, size=(4,))
    w2 = rng.normal(0.0, 0.3, size=(4, 4))
    b2 = rng.normal(0.0, 0.1, size=(4,))
    head_w = rng.normal(0.0, 0.5, size=(4, 1))
    y_e2e = rng.normal(0.0, 1.0, size=(6,))

    mean = np.mean(x_e2e, axis=-1, keepdims=True)
    var = np.var(x_e2e, axis=-1, keepdims=True)
    h = (x_e2e - mean) / np.sqrt(var + 1e-5)
    a1 = np.maximum(0.0, h @ w1 + b1)
    out = x_e2e + (a1 @ w2 + b2)
    preds = (out @ head_w).reshape(-1)
    loss = float(np.mean((preds - y_e2e) ** 2))
    return loss, out


def grade(payload: dict, seed: int = 202) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    # 1. Exact MSE on mismatched (5,) and (5, 1)
    expected_mm_loss = float(np.mean(np.array([-0.2, 0.5, 0.0, 0.5, -0.5]) ** 2))
    loss_mm = float(payload.get("loss_mm", -1.0))
    grad_shape = payload.get("grad_mm_shape", [])
    bcast_ok = abs(loss_mm - expected_mm_loss) < 1e-9 and grad_shape == [5]
    add("no-broadcast-collapse", "Mismatched (N,) and (N,1) compute elementwise MSE", bcast_ok, f"loss={loss_mm:.6f} (expected {expected_mm_loss:.6f}), grad_shape={grad_shape}")

    # 2. LayerNorm axis -1
    means = np.asarray(payload.get("ln_row_means", [99.0]), dtype=np.float64)
    row0_var = float(payload.get("ln_row0_var", 0.0))
    row0_shift = float(payload.get("ln_row0_shift", 99.0))
    ln_ok = bool(np.allclose(means, 0.0, atol=1e-5)) and abs(row0_var - 1.0) < 1e-2 and row0_shift < 1e-9
    add("layernorm-feature-axis", "LayerNorm normalizes per sample along axis -1", ln_ok, f"row0_var={row0_var:.4f}, batch_leak={row0_shift:.2e}")

    # 3. No aliasing / skip corruption
    mutated = bool(payload.get("input_mutated", True))
    skip_err = float(payload.get("skip_err", 99.0))
    exp_loss, exp_out = _expected_forward(seed=seed)
    e2e_out = np.asarray(payload.get("e2e_out", []), dtype=np.float64)
    e2e_ok = e2e_out.shape == exp_out.shape and np.allclose(e2e_out, exp_out, atol=1e-6) and abs(float(payload.get("e2e_loss", -1.0)) - exp_loss) < 1e-6
    alias_ok = (not mutated) and skip_err < 1e-9 and e2e_ok
    add("no-aliased-skip", "Residual skip isolated without in-place aliasing", alias_ok, f"input_mutated={mutated}, skip_err={skip_err:.2e}, e2e_ok={e2e_ok}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} patch checks passed",
        "checks": checks,
        "metrics": {
            "loss_mm": loss_mm,
            "ln_row0_var": row0_var,
            "skip_err": skip_err,
            "e2e_loss": float(payload.get("e2e_loss", 0.0)),
        },
    }
