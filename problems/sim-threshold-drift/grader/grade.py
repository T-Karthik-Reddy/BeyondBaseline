import math


def _expected_adj(t: float, p_tr: float, p_de: float) -> float:
    logit = math.log(t / (1.0 - t)) + math.log(p_tr / (1.0 - p_tr)) - math.log(p_de / (1.0 - p_de))
    return 1.0 / (1.0 + math.exp(-logit))


def grade(payload: dict, seed: int = 910) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    pipe = payload.get("pipe") or {}
    base_t = float(pipe.get("base_threshold", -1.0))
    deploy_t = float(pipe.get("deploy_threshold", -1.0))
    deploy_prior = float(payload.get("deploy_prior", 0.75))

    add(
        "val-threshold-selection",
        "Threshold maximizes F1 on the holdout validation set, not train",
        abs(base_t - 0.75) < 1e-6,
        f"base_threshold={base_t} (expected 0.75)",
    )

    exp_high = _expected_adj(0.75, 0.5, deploy_prior)
    exp_low = _expected_adj(0.5, 0.5, 0.2)
    adj_low = float(payload.get("adj_low", -1.0))
    add(
        "bayes-prior-adjustment",
        "Deployment threshold applies Bayes log-odds prior-shift adjustment",
        abs(deploy_t - exp_high) < 1e-5 and abs(adj_low - exp_low) < 1e-5,
        f"deploy_t={deploy_t:.5f} (exp {exp_high:.5f}), adj_low={adj_low:.5f} (exp {exp_low:.5f})",
    )

    zp = payload.get("zero_pred") or {}
    zt = payload.get("zero_true") or {}
    zero_ok = (
        zp.get("precision") == 0.0
        and zp.get("recall") == 0.0
        and zp.get("f1") == 0.0
        and zt.get("precision") == 0.0
        and zt.get("recall") == 0.0
        and zt.get("f1") == 0.0
    )
    add(
        "zero-safe-metrics",
        "Precision, recall, and F1 handle zero denominators cleanly",
        zero_ok,
        f"zero_pred={zp}, zero_true={zt}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"base_threshold": base_t, "deploy_threshold": deploy_t},
    }
