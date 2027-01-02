def grade(payload: dict, seed: int = 913) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "mask-axis",
        "Key-padding mask expands to shape (B, 1, S)",
        payload.get("mask_shape") == [3, 1, 6],
        f"mask_shape={payload.get('mask_shape')}",
    )

    add(
        "zero-pad-attention",
        "Padded key positions receive zero attention weight",
        (not payload.get("has_nan"))
        and float(payload.get("pad_weight_max", 1.0)) < 1e-7
        and float(payload.get("row_sum_err", 1.0)) < 1e-6,
        f"pad_weight_max={payload.get('pad_weight_max')}, row_sum_err={payload.get('row_sum_err')}",
    )

    add(
        "batch-invariance",
        "Padded batched output matches unpadded single-sequence output",
        float(payload.get("unpad_out_err", 1.0)) < 1e-6
        and float(payload.get("unpad_pool_err", 1.0)) < 1e-6,
        f"unpad_out_err={payload.get('unpad_out_err')}, unpad_pool_err={payload.get('unpad_pool_err')}",
    )

    add(
        "mean-pooling",
        "Mean pooling divides by valid token count, not padded length",
        float(payload.get("syn_pool_err", 1.0)) < 1e-6,
        f"syn_pool_err={payload.get('syn_pool_err')}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"pad_weight_max": payload.get("pad_weight_max", 1.0)},
    }
