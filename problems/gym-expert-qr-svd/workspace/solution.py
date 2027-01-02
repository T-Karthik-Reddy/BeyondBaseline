import numpy as np


def modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute reduced QR factorization A = Q @ R via modified Gram-Schmidt."""
    raise NotImplementedError("Implement modified_gram_schmidt")


def back_substitution(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve upper-triangular system R @ x = y."""
    raise NotImplementedError("Implement back_substitution")


def qr_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve min_x ||A @ x - b||_2 using MGS QR and back-substitution."""
    raise NotImplementedError("Implement qr_least_squares")
