import numpy as np

from data import exact_kernel, exact_ridge_error, load_data


def fourier_features(X, n_features, gamma, rng, variant):
    # TODO: "phase" and "paired"
    return np.zeros((len(X), n_features))


def kernel_error(X, n_features, gamma, rng, variant):
    # TODO: compare the features with exact_kernel over pairs of different rows
    return 1.0


def measure(score, sizes, seeds):
    # TODO: average over the seeds
    return [{"n_features": size, "mean": float(score(size, np.random.default_rng(0))), "se": 0.0} for size in sizes]


def fit_rate(rows):
    # TODO: slope of log(error) against log(n_features)
    return 0.0


def ridge_error(X, y, X_test, y_test, n_features, gamma, lam, rng):
    # TODO: fit a linear model on the features
    return float(np.std(y_test))


def check_claims(phase, paired, model, exact_error):
    # TODO: decide from the numbers
    return {"rate": True, "model": True, "same_accuracy": True}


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
