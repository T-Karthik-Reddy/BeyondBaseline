def grade(payload: dict, seed: int = 924) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("shapes", "Codebook and code shapes are valid and finite",
        payload.get("cb_shape") == [4, 16, 4]
        and payload.get("codes_shape") == [240, 4]
        and payload.get("cb_finite") is True,
        f"cb_shape={payload.get('cb_shape')}, codes_shape={payload.get('codes_shape')}")
    add("mse", "Subspace k-means codebooks achieve low reconstruction MSE (< 3.0 vs ~16 raw variance)",
        isinstance(payload.get("mse"), (int, float)) and payload["mse"] < 3.0,
        f"MSE={payload.get('mse'):.4f}" if isinstance(payload.get("mse"), (int, float)) else "missing MSE")
    add("encode_opt", "pq_encode assigns every subspace slice to its exact nearest centroid",
        payload.get("encode_optimal") is True,
        f"encode_optimal={payload.get('encode_optimal')}")
    add("adc_exact", "ADC lookup matches exact squared L2 to reconstructed vectors",
        isinstance(payload.get("adc_max_err"), (int, float)) and payload["adc_max_err"] < 1e-9,
        f"max_err={payload.get('adc_max_err')}")
    add("recall10", "PQ + ADC achieves strong Recall@10 (>= 0.85) on clustered vectors",
        isinstance(payload.get("rec10"), (int, float)) and payload["rec10"] >= 0.85,
        f"Recall@10={payload.get('rec10'):.4f}" if isinstance(payload.get("rec10"), (int, float)) else "missing")
    add("recall_fn", "recall_at_k exact on perfect and partial rankings",
        isinstance(payload.get("rec_perfect"), (int, float)) and abs(payload["rec_perfect"] - 1.0) < 1e-9
        and isinstance(payload.get("rec_partial"), (int, float)) and abs(payload["rec_partial"] - 0.25) < 1e-9,
        f"perfect={payload.get('rec_perfect')}, partial={payload.get('rec_partial')}")
    add("validation", "Invalid m/k raise ValueError",
        payload.get("bad_raised") is True,
        f"bad_raised={payload.get('bad_raised')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "checks_passed": passed,
            "checks_total": len(checks),
            "recall_at_10": round(float(payload.get("rec10", 0.0)), 4),
        },
    }
