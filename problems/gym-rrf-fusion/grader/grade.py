def grade(payload: dict, seed: int = 603) -> dict:
    got = list(payload["fused"])
    expected = ["d1", "d2", "d3", "d4"]
    ok = got == expected
    return {"passed": ok, "score": 100 if ok else 0, "summary": "1/1 checks passed" if ok else f"Expected {expected}, got {got}", "checks": [{"id": "rrf", "name": "Fused ranking matches exact RRF order", "passed": ok, "message": f"got={got}"}], "metrics": {"checks_passed": int(ok)}}
