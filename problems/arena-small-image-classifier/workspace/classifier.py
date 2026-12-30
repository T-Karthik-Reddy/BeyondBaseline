import numpy as np


def train(images: np.ndarray, labels: np.ndarray) -> object:
    """Starter: remember every training image."""
    return {"images": images.reshape(len(images), -1), "labels": labels}


def predict(model, images: np.ndarray) -> np.ndarray:
    """Give each image the label of the most similar training image."""
    flat = images.reshape(len(images), -1)
    out = []
    for image in flat:
        distance = ((model["images"] - image) ** 2).sum(axis=1)
        out.append(model["labels"][np.argmin(distance)])
    return np.array(out)
