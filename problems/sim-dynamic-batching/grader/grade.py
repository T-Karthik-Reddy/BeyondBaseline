def grade(payload: dict, seed: int = 915) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "order-preserved",
        "Responses are returned in the original request order",
        payload.get("response_ids") == payload.get("expected_ids")
        and payload.get("empty_responses") == [],
        f"got={payload.get('response_ids')}, expected={payload.get('expected_ids')}",
    )

    budget = int(payload.get("budget", 100))
    seen = payload.get("seen_batch_tokens") or []
    seen_ok = all((len(b) == 1 or sum(b) <= budget) and len(b) <= 3 for b in seen)
    packed_sums = payload.get("packed_token_sums") or []
    packed_sizes = payload.get("packed_sizes") or []
    packed_ok = all(sz == 1 or s <= 100 for sz, s in zip(packed_sizes, packed_sums)) and sum(packed_sizes) == 4
    add(
        "token-budget",
        "Scheduler enforces max_tokens and max_batch_size (singleton allowed if > budget)",
        seen_ok and packed_ok,
        f"seen={seen}, budget={budget}, packed_sums={packed_sums}",
    )

    add(
        "flush-tail",
        "Queue flush emits trailing partial batch without dropping requests",
        payload.get("flat_emitted") == payload.get("expected_ids"),
        f"flat_emitted={payload.get('flat_emitted')}",
    )

    waste_ratio = float(payload.get("burst_waste_ratio", 1.0))
    shift_ok = (
        bool(payload.get("burst_order_ok"))
        and bool(payload.get("burst_budget_ok"))
        and bool(payload.get("burst_flush_ok"))
        and waste_ratio <= 0.35
    )
    add(
        "constraint-shift-mixed-burst",
        "[Constraint Shift] 24-request mixed burst keeps order, budget, flush & <= 35% padding waste",
        shift_ok,
        f"order={payload.get('burst_order_ok')}, budget={payload.get('burst_budget_ok')}, flush={payload.get('burst_flush_ok')}, waste={waste_ratio:.3f}",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "num_model_batches": len(seen),
            "burst_num_batches": int(payload.get("burst_num_batches", 0)),
            "burst_waste_ratio": round(waste_ratio, 4),
        },
    }
