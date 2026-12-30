import numpy as np


CLASSES = ("circle", "square", "plus", "cross", "two horizontal bars", "two vertical bars")


def _images(seed, n=2100, size=14):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CLASSES), n)
    grid = np.arange(size)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    images = np.zeros((n, size, size))
    for i in range(n):
        cx, cy = rng.uniform(4.5, 8.5, 2)
        r = rng.uniform(2.6, 4.2)
        u, v = xx - cx, yy - cy
        box = np.maximum(np.abs(u), np.abs(v))
        masks = (
            np.abs(np.hypot(u, v) - r) < 0.75,
            np.abs(box - r) < 0.75,
            ((np.abs(u) < 0.75) | (np.abs(v) < 0.75)) & (box <= r),
            ((np.abs(u - v) < 1.0) | (np.abs(u + v) < 1.0)) & (box <= r),
            ((np.abs(v - r * 0.6) < 0.75) | (np.abs(v + r * 0.6) < 0.75)) & (np.abs(u) <= r),
            ((np.abs(u - r * 0.6) < 0.75) | (np.abs(u + r * 0.6) < 0.75)) & (np.abs(v) <= r),
        )
        images[i] = masks[labels[i]] * rng.uniform(0.7, 1.1)
    images += rng.normal(0.0, 0.28, images.shape)
    return images[:1500], labels[:1500], images[1500:], labels[1500:]


def grade(payload: dict, seed: int = 91, ref_elapsed_ms: float | None = None) -> dict:
    truth = _images(seed)[3]
    labels = np.asarray(payload.get("labels") or [])
    quality = float(np.mean(labels == truth)) if labels.shape == truth.shape else 0.0
    size_kb = float(payload.get("model_bytes", 1e9)) / 1024.0
    elapsed = float(payload.get("elapsed_ms", 1e9))
    # Browser clocks are coarse, so very short times are treated as 2 ms.
    ratio = max(2.0, elapsed) / max(2.0, float(ref_elapsed_ms or elapsed))

    checks = [
        {"id": "quality", "name": "Accuracy >= 0.87 (Gold >= 0.94)", "passed": quality >= 0.87, "message": f"Accuracy={quality:.3f}"},
        {"id": "size", "name": "Model size <= 100 KB (Gold <= 20 KB)", "passed": size_kb <= 100, "message": f"{size_kb:.1f} KB"},
        {"id": "latency", "name": "Prediction time <= 6x ref (Gold <= 2x)", "passed": ratio <= 6.0, "message": f"{ratio:.2f}x ref"},
    ]
    passed = all(c["passed"] for c in checks)
    gold = passed and quality >= 0.94 and size_kb <= 20 and ratio <= 2.0
    tier = "gold" if gold else "pass" if passed else "baseline"

    quality_part = np.clip((quality - 0.4) / (0.97 - 0.4), 0.0, 1.0) * 60.0
    size_part = np.clip(1.0 - np.log(max(size_kb, 5.0) / 5.0) / np.log(2300.0 / 5.0), 0.0, 1.0) * 25.0
    speed_part = np.clip(1.0 - max(0.0, ratio - 1.0) / 5.0, 0.0, 1.0) * 15.0
    pareto = float(round(quality_part + size_part + speed_part, 1))
    return {
        "passed": passed,
        "score": round(pareto),
        "summary": f"Tier: {tier.upper()} · Accuracy={quality:.3f} · {size_kb:.1f} KB · Pareto {pareto}/100",
        "checks": checks,
        "metrics": {
            "accuracy": round(quality, 4),
            "model_size_kb": round(size_kb, 2),
            "latency_ratio": round(ratio, 2),
            "pareto_score": pareto,
            "tier": tier,
        },
    }
