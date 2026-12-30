import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def _features(images: np.ndarray) -> np.ndarray:
    """Self-correlation: how well each image matches a shifted copy of itself."""
    power = np.abs(np.fft.rfft2(images, s=(20, 20))) ** 2
    corr = np.fft.irfft2(power, s=(20, 20))
    near = np.concatenate([corr[:, :9, :9], corr[:, -8:, :9]], axis=1)
    profile = np.sort(np.concatenate([images.sum(axis=1), images.sum(axis=2)], axis=1).reshape(len(images), 2, -1), axis=2)
    return np.concatenate([near.reshape(len(images), -1), profile.reshape(len(images), -1)], axis=1)


def train(images: np.ndarray, labels: np.ndarray) -> object:
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(_features(images), labels)
    return model.coef_.astype(np.float32), model.intercept_.astype(np.float32)


def predict(model, images: np.ndarray) -> np.ndarray:
    weights, bias = model
    return np.argmax(_features(images) @ weights.T + bias, axis=1)
