import numpy as np


def grade(payload: dict, seed: int = 403) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    g_ok = (
        abs(payload["g_empty"] - 0.0) < 1e-9
        and abs(payload["g_pure"] - 0.0) < 1e-9
        and abs(payload["g_bal"] - 0.5) < 1e-9
        and abs(payload["g_3"] - (2.0 / 3.0)) < 1e-9
    )
    add("gini", "Gini impurity (empty, pure, binary, 3-class)", g_ok, f"bal={payload['g_bal']:.3f}, 3-cls={payload['g_3']:.3f}")

    feat = int(payload["feat"])
    thr = float(payload["thr"])
    gain = float(payload["gain"])
    split_ok = feat == 1 and 1.9 <= thr <= 3.1 and abs(gain - 0.5) < 1e-8
    add("best-split", "Finds optimal feature, midpoint & max gain", split_ok, f"feat={feat}, thr={thr:.3f}, gain={gain:.3f}")

    pure_ok = payload["pure_split"][0] == -1 and abs(payload["pure_split"][2]) < 1e-9
    add("pure-node", "Pure node returns (-1, 0.0, 0.0)", pure_ok, f"got {payload['pure_split']}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count, "best_gain": gain},
    }
