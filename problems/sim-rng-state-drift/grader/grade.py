def grade(payload: dict, seed: int = 907) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    out = payload.get("out") or {}
    batches = out.get("batches") or []
    unique_batches = len({tuple(b) for b in batches})
    add(
        "advancing-batches",
        "Batches advance the RNG stream instead of repeating identically",
        unique_batches >= 2 and payload.get("deterministic") is True,
        f"unique_batches={unique_batches}/{len(batches)}, deterministic={payload.get('deterministic')}",
    )

    cont = out.get("continuous") or []
    res = out.get("resumed") or []
    resume_ok = (
        len(cont) == len(res)
        and len(cont) > 0
        and all(abs(a - b) < 1e-12 for a, b in zip(cont, res))
    )
    add(
        "checkpoint-rng-resume",
        "Resumed checkpoint reproduces the uninterrupted RNG sequence",
        resume_ok,
        f"cont_tail={cont[-3:] if cont else None}, res_tail={res[-3:] if res else None}",
    )

    n_samples = int(payload.get("n_samples", 24))
    train_idx = out.get("train_idx") or []
    val_idx = out.get("val_idx") or []
    tset, vset = set(train_idx), set(val_idx)
    disjoint = tset.isdisjoint(vset) and (tset | vset) == set(range(n_samples))
    add(
        "disjoint-split",
        "Train and validation splits are disjoint and cover all samples",
        disjoint and len(train_idx) == len(tset) and len(val_idx) == len(vset),
        f"overlap={len(tset & vset)}, union={len(tset | vset)}/{n_samples}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"unique_batches": unique_batches, "split_overlap": len(tset & vset)},
    }
