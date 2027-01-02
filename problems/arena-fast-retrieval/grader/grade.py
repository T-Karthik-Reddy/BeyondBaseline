import numpy as np


def _vectors(seed):
    rng = np.random.default_rng(seed)
    n_docs, n_queries, dim, latent = 4000, 120, 64, 14
    basis = rng.normal(size=(latent, dim))
    centers = rng.normal(size=(40, latent)) * 1.6
    n = n_docs + n_queries
    z = centers[rng.integers(0, 40, n)] + rng.normal(size=(n, latent))
    x = z @ basis + 0.55 * rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x[:n_docs], x[n_docs:]


def grade(payload: dict, seed: int = 77, ref_elapsed_ms: float | None = None) -> dict:
    docs, queries = _vectors(seed)
    truth = np.argsort(-(queries @ docs.T), axis=1)[:, :10]
    found = payload.get("found") or []
    valid = len(found) == len(truth) and all(isinstance(r, list) and len(r) == 10 for r in found)
    # Sets, so returning one document ten times counts once.
    quality = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth.tolist())])) if valid else 0.0
    raw_bytes = payload.get("index_bytes", 1e9)
    valid_bytes = (
        isinstance(raw_bytes, (int, float))
        and not isinstance(raw_bytes, bool)
        and np.isfinite(raw_bytes)
        and float(raw_bytes) >= 16.0
    )
    size_kb = float(raw_bytes) / 1024.0 if valid_bytes else 9999.0
    elapsed = float(payload.get("elapsed_ms", 1e9))
    has_ref = ref_elapsed_ms is not None and float(ref_elapsed_ms) > 0
    # Browser clocks are coarse, so very short times are treated as 2 ms.
    ratio = (max(2.0, elapsed) / max(2.0, float(ref_elapsed_ms))) if has_ref else 99.0

    checks = [
        {"id": "quality", "name": "Recall@10 >= 0.90 (Gold >= 0.94)", "passed": quality >= 0.90, "message": f"Recall@10={quality:.3f}"},
        {"id": "size", "name": "Index size <= 300 KB & >= 16 B (Gold <= 80 KB)", "passed": bool(valid_bytes and size_kb <= 300), "message": f"{size_kb:.1f} KB" if valid_bytes else f"Invalid index_bytes: {raw_bytes}"},
        {"id": "latency", "name": "Search time <= 6x ref (Gold <= 2x)", "passed": bool(has_ref and ratio <= 6.0), "message": f"{ratio:.2f}x ref" if has_ref else "Missing reference timing"},
    ]
    passed = all(c["passed"] for c in checks)
    gold = passed and quality >= 0.94 and size_kb <= 80 and ratio <= 2.0
    tier = "gold" if gold else "pass" if passed else "baseline"

    quality_part = np.clip((quality - 0.5) / (0.97 - 0.5), 0.0, 1.0) * 60.0
    size_part = np.clip(1.0 - np.log(max(size_kb, 40.0) / 40.0) / np.log(2000.0 / 40.0), 0.0, 1.0) * 25.0
    speed_part = np.clip(1.0 - max(0.0, ratio - 1.0) / 5.0, 0.0, 1.0) * 15.0
    pareto = float(round(quality_part + size_part + speed_part, 1))
    return {
        "passed": passed,
        "score": round(pareto),
        "summary": f"Tier: {tier.upper()} · Recall@10={quality:.3f} · {size_kb:.1f} KB · Pareto {pareto}/100",
        "checks": checks,
        "metrics": {
            "recall_at_10": round(quality, 4),
            "index_size_kb": round(size_kb, 2),
            "latency_ratio": round(ratio, 2),
            "pareto_score": pareto,
            "tier": tier,
        },
    }
