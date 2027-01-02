import numpy as np


def fit_pq(
    vectors: np.ndarray,
    m: int = 4,
    k: int = 16,
    max_iter: int = 25,
    seed: int = 0,
) -> np.ndarray:
    """Learn m subspace k-means codebooks of shape (m, k, D // m)."""
    raise NotImplementedError("Implement fit_pq")


def pq_encode(vectors: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    """Encode vectors (N, D) into integer codes (N, m)."""
    raise NotImplementedError("Implement pq_encode")


def pq_asymmetric_distances(
    query: np.ndarray,
    codes: np.ndarray,
    codebooks: np.ndarray,
) -> np.ndarray:
    """Compute squared L2 ADC distances (N,) via (m, k) lookup table."""
    raise NotImplementedError("Implement pq_asymmetric_distances")


def recall_at_k(true_neighbors, approx_neighbors, k: int) -> float:
    """Compute mean Recall@k across all queries."""
    raise NotImplementedError("Implement recall_at_k")
