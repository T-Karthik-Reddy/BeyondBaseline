import numpy as np


def lora_forward(
    x: np.ndarray,
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute y = x @ W.T + (alpha / r) * (x @ A.T @ B.T)."""
    raise NotImplementedError("Implement lora_forward")


def lora_backward(
    grad_y: np.ndarray,
    x: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact analytical gradients (grad_A, grad_B)."""
    raise NotImplementedError("Implement lora_backward")


def lora_merge(
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Return a new array W_merged = W + (alpha / r) * (B @ A)."""
    raise NotImplementedError("Implement lora_merge")
