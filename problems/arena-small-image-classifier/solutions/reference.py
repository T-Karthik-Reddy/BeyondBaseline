import numpy as np
from sklearn.linear_model import LogisticRegression


def _features(images: np.ndarray) -> np.ndarray:
    spectrum = np.log1p(np.abs(np.fft.rfft2(images, s=(16, 16))))
    columns = np.sort(images.sum(axis=1), axis=1)
    rows = np.sort(images.sum(axis=2), axis=1)
    return np.concatenate([spectrum.reshape(len(images), -1), columns, rows], axis=1)


def train(images: np.ndarray, labels: np.ndarray) -> object:
    x = _features(images)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-9
    fitted = LogisticRegression(C=0.05, max_iter=500).fit((x - mean) / std, labels)
    # Fold the scaling into the weights, so only two arrays need to be stored.
    weights = fitted.coef_ / std
    bias = fitted.intercept_ - weights @ mean
    return {"w": weights.astype(np.float32), "b": bias.astype(np.float32)}


def predict(model, images: np.ndarray) -> np.ndarray:
    return np.argmax(_features(images) @ model["w"].T + model["b"], axis=1)
