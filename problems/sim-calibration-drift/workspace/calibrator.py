"""Temperature calibration and ECE evaluation pipeline."""
from __future__ import annotations

import numpy as np

from ece import expected_calibration_error
from scaling import apply_temperature
from validator import validate_temperature


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def calibrate_and_evaluate(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    n_bins: int = 10,
) -> dict:
    """Validate T, scale logits, convert to probabilities, and compute ECE."""
    t = validate_temperature(temperature)
    scaled = apply_temperature(logits, t)
    probs = _sigmoid(scaled)
    ece = expected_calibration_error(probs, labels, n_bins=n_bins)
    return {
        "temperature": t,
        "probs": [float(v) for v in probs],
        "ece": float(ece),
    }
