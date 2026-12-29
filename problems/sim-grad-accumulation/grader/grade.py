import math


def grade(payload: dict, seed: int = 808) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    diff = float(payload.get("accum_param_diff", 1e9))
    accum_ok = diff < 1e-8 and payload.get("accum_opt_steps") == payload.get("full_opt_steps") == 1
    add(
        "scaled-accum",
        "Gradient accumulation matches full-batch step",
        accum_ok,
        f"max param diff={diff:.2e}, opt_steps={payload.get('accum_opt_steps')}",
    )

    rng_diff = float(payload.get("eval_rng_diff", 1e9))
    nodrop_diff = float(payload.get("eval_nodrop_diff", 1e9))
    eval_ok = rng_diff < 1e-10 and nodrop_diff < 1e-10
    add(
        "eval-no-dropout",
        "eval() disables dropout deterministically",
        eval_ok,
        f"rng_diff={rng_diff:.2e}, vs_p0_diff={nodrop_diff:.2e}",
    )

    cur_step = int(payload.get("sched_current_step", -1))
    exp_step = int(payload.get("sched_expected_step", -2))
    expected_lr = 0.005 + (0.25 - 0.005) * 0.5 * (1.0 + math.cos(math.pi * (20.0 / 45.0)))
    got_lr = float(payload.get("sched_final_lr", -1.0))
    sched_ok = cur_step == 20 and exp_step == 20 and abs(got_lr - expected_lr) < 1e-6
    add(
        "scheduler-opt-step",
        "Scheduler steps once per optimizer update",
        sched_ok,
        f"step={cur_step} (expected 20), lr={got_lr:.5f} (expected {expected_lr:.5f})",
    )

    val_acc = float(payload.get("val_acc", 0.0))
    conv_ok = val_acc >= 0.85 and math.isfinite(float(payload.get("final_loss", float("nan"))))
    add(
        "val-convergence",
        "Validation accuracy >= 0.85 after training",
        conv_ok,
        f"val_acc={val_acc:.3f}, final_loss={float(payload.get('final_loss', 0.0)):.4f}",
    )

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "accum_param_diff": diff,
            "eval_rng_diff": rng_diff,
            "sched_step": cur_step,
            "val_acc": val_acc,
        },
    }
