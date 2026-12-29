import numpy as np


def forward(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, dict]:
    # TODO: compute z1, h1=tanh(z1), y_hat and save intermediates in cache
    y_hat = np.zeros((X.shape[0], W2.shape[1]), dtype=np.float64)
    return y_hat, {"X": X, "W1": W1, "W2": W2, "h1": np.zeros((X.shape[0], W1.shape[1]))}


def mse_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    # TODO: compute mean squared error across all N*O entries
    return 0.0


def backward(y: np.ndarray, y_hat: np.ndarray, cache: dict) -> dict:
    # TODO: return analytical gradients dW1, db1, dW2, db2
    return {
        "dW1": np.zeros_like(cache["W1"], dtype=np.float64),
        "db1": np.zeros(cache["W1"].shape[1], dtype=np.float64),
        "dW2": np.zeros_like(cache["W2"], dtype=np.float64),
        "db2": np.zeros(cache["W2"].shape[1], dtype=np.float64),
    }
