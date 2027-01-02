import json
import time
import numpy as np
import model


def _generate_data(seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_train, n_test, d = 1600, 600, 8
    X = rng.normal(0.0, 1.0, size=(n_train + n_test, d))
    # Non-linear decision surface with imbalanced positive class (~20%)
    score = (
        1.4 * X[:, 0] * X[:, 1]
        + 1.1 * (X[:, 2] ** 2 - 1.0)
        - 1.2 * X[:, 3]
        + 0.9 * X[:, 4]
        - 0.6 * X[:, 5] ** 2
        - 1.9
        + rng.normal(0.0, 0.35, size=(n_train + n_test,))
    )
    y = (score > 0.0).astype(np.int64)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _to_plain_artifact(obj, depth=0):
    if depth > 6:
        raise ValueError("artifact nested too deeply")
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (list, tuple)):
        return [_to_plain_artifact(v, depth + 1) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_plain_artifact(v, depth + 1) for k, v in obj.items()}
    raise ValueError(f"artifact must contain only plain arrays/dicts/scalars, got {type(obj).__name__}")


def run_extract(seed: int = 2026):
    X_tr, y_tr, X_te, _ = _generate_data(seed)
    t0 = time.perf_counter()
    out = model.train_and_predict(X_tr, y_tr, X_te)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = np.asarray(out["preds"], dtype=np.int64)
    raw_artifact = out.get("artifact")
    plain_artifact = _to_plain_artifact(raw_artifact) if raw_artifact is not None else None
    model_bytes = int(out.get("model_bytes", 9999999)) if "model_bytes" in out else 0
    return {
        "preds": preds.tolist(),
        "artifact": plain_artifact,
        "model_bytes": model_bytes,
        "elapsed_ms": float(elapsed_ms),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
