import math
import numpy as np


def _make_experts(E: int, D: int, rng: np.random.Generator):
    Ws = [rng.normal(scale=0.5, size=(D, D)) for _ in range(E)]
    return [lambda batch, _W=W: batch @ _W for W in Ws]


def _ref_moe(x, logits, experts, top_k=2, capacity_factor=1.25):
    T, D = x.shape
    E = logits.shape[1]
    sh = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    idx = np.argsort(-probs, axis=1, kind="stable")[:, :top_k].astype(np.intp)
    tp = probs[np.arange(T, dtype=np.intp)[:, None], idx]
    tw = tp / np.sum(tp, axis=1, keepdims=True)
    pre = np.bincount(idx.ravel().astype(np.intp), minlength=E).astype(np.float64)
    aux = float(E * np.sum((pre / (T * top_k)) * np.mean(probs, axis=0)))
    cap = max(1, int(math.ceil(capacity_factor * T * top_k / E)))
    out = np.zeros((T, D), dtype=np.float64)
    counts = [0] * E
    dropped = 0
    for t in range(T):
        for r in range(top_k):
            e = int(idx[t, r])
            if counts[e] < cap:
                out[t] += experts[e](x[t:t + 1])[0] * tw[t, r]
                counts[e] += 1
            else:
                dropped += 1
    return out, aux, dropped, cap, counts


def _close(got, want, atol=1e-8):
    try:
        g = np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == np.shape(want) and bool(np.allclose(g, want, atol=atol, rtol=0))


def grade(payload: dict, seed: int = 923) -> dict:
    rng = np.random.default_rng(seed)

    T, D, E = 12, 6, 4
    x = rng.normal(size=(T, D))
    logits = rng.normal(scale=1.5, size=(T, E))
    exp1 = _make_experts(E, D, rng)
    out1, aux1, drop1, cap1, cnt1 = _ref_moe(x, logits, exp1, top_k=2, capacity_factor=1.0)

    x_bal = rng.normal(size=(8, 4))
    exp_bal = _make_experts(4, 4, rng)
    out_b, aux_b, drop_b, cap_b, cnt_b = _ref_moe(x_bal, np.zeros((8, 4)), exp_bal, top_k=4, capacity_factor=1.0)

    x_col = rng.normal(size=(6, 4))
    logits_col = np.full((6, 4), -1000.0)
    logits_col[:, 2] = 1000.0
    exp_col = _make_experts(4, 4, rng)
    out_c, aux_c, drop_c, cap_c, cnt_c = _ref_moe(x_col, logits_col, exp_col, top_k=1, capacity_factor=1.0)

    c1 = payload.get("case1", {})
    cb = payload.get("case_bal", {})
    cc = payload.get("case_col", {})

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("output_c1", "Top-2 routed & combined output matches reference",
        _close(c1.get("output"), out1, atol=1e-9),
        "checked (12, 6) combined output")
    add("capacity_c1", "Capacity, dropped_count, and expert_counts exact",
        c1.get("capacity") == cap1
        and c1.get("dropped_count") == drop1
        and c1.get("expert_counts") == cnt1
        and sum(c1.get("expert_counts", [])) + c1.get("dropped_count", -1) == T * 2
        and payload.get("calls1") == cnt1,
        f"cap={c1.get('capacity')}, dropped={c1.get('dropped_count')}, counts={c1.get('expert_counts')}")
    add("aux_c1", "Switch-Transformer aux_loss matches reference",
        _close(c1.get("aux_loss"), aux1, atol=1e-9),
        f"got {c1.get('aux_loss')}, want {aux1}")
    add("balanced", "Balanced routing yields aux_loss == 1.0 and zero drops",
        _close(cb.get("aux_loss"), 1.0, atol=1e-9)
        and cb.get("dropped_count") == 0
        and _close(cb.get("output"), out_b, atol=1e-9),
        f"balanced aux_loss={cb.get('aux_loss')}")
    add("collapsed_stable", "Extreme logits (+/-1000) stay finite and give aux_loss == E",
        _close(cc.get("aux_loss"), 4.0, atol=1e-9)
        and cc.get("expert_counts") == cnt_c
        and payload.get("calls_col") == cnt_c
        and _close(cc.get("output"), out_c, atol=1e-9),
        f"collapsed aux_loss={cc.get('aux_loss')}, counts={cc.get('expert_counts')}")
    add("validation", "Invalid top_k and capacity_factor raise ValueError",
        payload.get("bad_raised") is True,
        f"bad_raised={payload.get('bad_raised')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
