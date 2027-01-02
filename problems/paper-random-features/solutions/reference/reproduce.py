import numpy as np

from data import exact_kernel, exact_ridge_error, load_data


def fourier_features(X, n_features, gamma, rng, variant):
    scale = np.sqrt(2.0 / n_features)
    n_directions = n_features if variant == "phase" else n_features // 2
    angles = X @ rng.normal(0.0, np.sqrt(2 * gamma), size=(X.shape[1], n_directions))
    if variant == "phase":
        return scale * np.cos(angles + rng.uniform(0, 2 * np.pi, size=n_directions))
    return scale * np.hstack([np.cos(angles), np.sin(angles)])


def kernel_error(X, n_features, gamma, rng, variant):
    Z = fourier_features(X, n_features, gamma, rng, variant)
    difference = Z @ Z.T - exact_kernel(X, X, gamma)
    pairs = np.triu_indices(len(X), k=1)
    return float(np.sqrt(np.mean(difference[pairs] ** 2)))


def measure(score, sizes, seeds):
    rows = []
    for size in sizes:
        values = np.array([score(size, np.random.default_rng(seed)) for seed in seeds])
        rows.append({"n_features": size, "mean": float(values.mean()), "se": float(values.std(ddof=1) / np.sqrt(len(values)))})
    return rows


def fit_rate(rows):
    x = np.log([r["n_features"] for r in rows])
    y = np.log([r["mean"] for r in rows])
    x = x - x.mean()
    return float(x @ y / (x @ x))


def ridge_error(X, y, X_test, y_test, n_features, gamma, lam, rng):
    Z = fourier_features(np.vstack([X, X_test]), n_features, gamma, rng, "paired")
    train, test = Z[: len(X)], Z[len(X):]
    weights = np.linalg.solve(train.T @ train + lam * np.eye(n_features), train.T @ y)
    return float(np.sqrt(np.mean((test @ weights - y_test) ** 2)))


def check_claims(phase, paired, model, exact_error):
    return {
        "rate": all(-0.6 <= fit_rate(rows) <= -0.4 for rows in (phase, paired)),
        "model": model[-1]["mean"] <= 1.05 * exact_error,
        "same_accuracy": all(abs(a["mean"] - b["mean"]) <= 2 * np.hypot(a["se"], b["se"]) for a, b in zip(phase, paired)),
    }


if __name__ == "__main__":
    X, y, X_test, y_test = load_data()
    sizes, gamma, lam = [32, 64, 128, 256, 512], 0.1, 0.3
    phase = measure(lambda d, rng: kernel_error(X, d, gamma, rng, "phase"), sizes, range(20))
    paired = measure(lambda d, rng: kernel_error(X, d, gamma, rng, "paired"), sizes, range(20))
    model = measure(lambda d, rng: ridge_error(X, y, X_test, y_test, d, gamma, lam, rng), sizes, range(10))
    exact = exact_ridge_error(X, y, X_test, y_test, gamma, lam)
    for a, b, m in zip(phase, paired, model):
        print(f"{a['n_features']:4} features  kernel error: phase {a['mean']:.3f}, paired {b['mean']:.3f}  test error {m['mean']:.3f}")
    print(f"slopes {fit_rate(phase):.2f} and {fit_rate(paired):.2f}, exact kernel test error {exact:.3f}")
    print(check_claims(phase, paired, model, exact))
