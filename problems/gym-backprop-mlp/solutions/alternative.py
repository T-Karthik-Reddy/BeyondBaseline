import numpy as np


def forward(X, W1, b1, W2, b2):
    X = np.asarray(X, dtype=np.float64)
    h = np.tanh(np.dot(X, W1) + b1)
    out = np.dot(h, W2) + b2
    return out, {"X": X, "W1": W1, "W2": W2, "h": h, "z": np.dot(X, W1) + b1}


def mse_loss(y_hat, y):
    e = y_hat - y
    return float(np.sum(e * e) / e.size)


def backward(y, y_hat, cache):
    n_elems = float(y.size)
    g_out = 2.0 * (y_hat - y) / n_elems
    dW2 = np.dot(cache["h"].T, g_out)
    db2 = g_out.sum(axis=0)
    # Use 1 / cosh^2(z), mathematically equal to 1 - tanh^2(z)
    sech2 = 1.0 / (np.cosh(cache["z"]) ** 2)
    g_z = np.dot(g_out, cache["W2"].T) * sech2
    dW1 = np.dot(cache["X"].T, g_z)
    db1 = g_z.sum(axis=0)
    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
