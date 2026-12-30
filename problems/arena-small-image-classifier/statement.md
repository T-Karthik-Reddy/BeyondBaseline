# Small Image Classifier

**AI policy: allowed.** Sort 14 x 14 pixel images into six shapes: circle, square, plus, cross, two horizontal bars and two vertical bars. Each shape has a random position, size and brightness, plus noise.

The starter compares each image with all 1,500 training images. It is accurate, but the "model" is the whole training set.

## Interface
Write two functions in `classifier.py`:

```python
def train(images: np.ndarray, labels: np.ndarray) -> object: ...     # images: (n, 14, 14)
def predict(model, images: np.ndarray) -> np.ndarray: ...            # labels: (n,)
```

The grader pickles the result of `train`, measures its size, and gives `predict` only the unpickled copy. Training time is not scored, but the whole run must stay within the time limit.

## Targets

| Metric | Starter | Pass | Gold |
|---|---:|---:|---:|
| **Accuracy** | ~0.94 | `>= 0.87` | `>= 0.94` |
| **Model size** | 2,309 KB | `<= 100 KB` | `<= 20 KB` |
| **Prediction time** (vs reference) | slow | `<= 6x` | `<= 2x` |
