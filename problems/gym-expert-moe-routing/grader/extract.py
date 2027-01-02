import json
import numpy as np
import solution


def _make_experts(E: int, D: int, rng: np.random.Generator, calls: list[int]):
    Ws = [rng.normal(scale=0.5, size=(D, D)) for _ in range(E)]
    experts = []
    for e in range(E):
        W = Ws[e]

        def fn(batch, _W=W, _e=e):
            calls[_e] += int(batch.shape[0])
            return batch @ _W

        experts.append(fn)
    return experts


def _pack(res: dict) -> dict:
    return {
        "output": np.asarray(res["output"], dtype=np.float64).tolist(),
        "aux_loss": float(res["aux_loss"]),
        "dropped_count": int(res["dropped_count"]),
        "capacity": int(res["capacity"]),
        "expert_counts": [int(c) for c in res["expert_counts"]],
    }


def run_extract(seed: int = 923):
    rng = np.random.default_rng(seed)

    # Case 1: general Top-2 with capacity dropping
    T, D, E = 12, 6, 4
    x = rng.normal(size=(T, D))
    logits = rng.normal(scale=1.5, size=(T, E))
    calls1 = [0] * E
    experts1 = _make_experts(E, D, rng, calls1)
    r1 = solution.moe_route_and_combine(x, logits, experts1, top_k=2, capacity_factor=1.0)

    # Case 2: perfectly balanced routing (aux_loss == 1.0)
    x_bal = rng.normal(size=(8, 4))
    logits_bal = np.zeros((8, 4))
    calls_bal = [0] * 4
    experts_bal = _make_experts(4, 4, rng, calls_bal)
    r_bal = solution.moe_route_and_combine(x_bal, logits_bal, experts_bal, top_k=4, capacity_factor=1.0)

    # Case 3: collapsed routing (all tokens pick expert 2 with huge logit)
    x_col = rng.normal(size=(6, 4))
    logits_col = np.full((6, 4), -1000.0)
    logits_col[:, 2] = 1000.0
    calls_col = [0] * 4
    experts_col = _make_experts(4, 4, rng, calls_col)
    r_col = solution.moe_route_and_combine(x_col, logits_col, experts_col, top_k=1, capacity_factor=1.0)

    # Validation checks
    bad_raised = True
    try:
        solution.moe_route_and_combine(x, logits, experts1, top_k=5, capacity_factor=1.0)
        bad_raised = False
    except ValueError:
        pass
    try:
        solution.moe_route_and_combine(x, logits, experts1, top_k=2, capacity_factor=0.0)
        bad_raised = False
    except ValueError:
        pass

    return {
        "case1": _pack(r1),
        "calls1": calls1,
        "case_bal": _pack(r_bal),
        "case_col": _pack(r_col),
        "calls_col": calls_col,
        "bad_raised": bool(bad_raised),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
