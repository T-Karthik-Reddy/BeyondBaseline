import numpy as np


def build_dataset(
    seed: int = 808,
    n_samples: int = 192,
    n_features: int = 12,
    n_classes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic multi-class classification dataset."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.8, size=(n_classes, n_features))
    per_class = n_samples // n_classes
    xs = []
    ys = []
    for c in range(n_classes):
        count = per_class if c < n_classes - 1 else (n_samples - per_class * (n_classes - 1))
        pts = centers[c] + rng.normal(0.0, 0.75, size=(count, n_features))
        xs.append(pts)
        ys.append(np.full(count, c, dtype=np.int64))
    X = np.vstack(xs).astype(np.float64)
    y = np.concatenate(ys)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]
