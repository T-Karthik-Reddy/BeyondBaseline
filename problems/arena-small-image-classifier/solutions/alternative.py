import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def _features(images: np.ndarray) -> np.ndarray:
    """Self-correlation: how well each image matches a shifted copy of itself."""
    imgs = np.asarray(images, dtype=np.float32)
    # Use compact 16x16 float32 FFT (power-of-two) for fast inference
    power = np.abs(np.fft.rfft2(imgs, s=(16, 16))) ** 2
    corr = np.fft.irfft2(power, s=(16, 16))
    near = np.concatenate([corr[:, :7, :7], corr[:, -6:, :7]], axis=1)
    profile = np.sort(
        np.concatenate([imgs.sum(axis=1), imgs.sum(axis=2)], axis=1).reshape(len(imgs), 2, -1),
        axis=2,
    )
    return np.concatenate([near.reshape(len(imgs), -1), profile.reshape(len(imgs), -1)], axis=1)


def train(images: np.ndarray, labels: np.ndarray) -> object:
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(_features(images), labels)
    return model.coef_.astype(np.float32), model.intercept_.astype(np.float32)


def predict(model, images: np.ndarray) -> np.ndarray:
    weights, bias = model
    return np.argmax(_features(images) @ weights.T + bias, axis=1)
