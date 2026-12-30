import json
import pickle
import time

import numpy as np

import classifier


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


def run_extract(seed: int = 91):
    train_x, train_y, test_x, _ = _images(seed)
    blob = pickle.dumps(classifier.train(train_x, train_y), protocol=4)
    model = pickle.loads(blob)
    best, labels = float("inf"), None
    for _ in range(3):
        start = time.perf_counter()
        labels = classifier.predict(model, test_x.copy())
        best = min(best, (time.perf_counter() - start) * 1000.0)
        if best > 1000.0:
            break
    return {
        "labels": np.asarray(labels).astype(int).tolist(),
        "model_bytes": len(blob),
        "elapsed_ms": float(best),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
