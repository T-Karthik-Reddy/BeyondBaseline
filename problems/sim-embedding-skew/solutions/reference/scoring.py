import numpy as np


def score_documents(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute L2-normalized cosine similarity between query_vec and each row of doc_matrix."""
    q = np.asarray(query_vec, dtype=np.float64)
    d = np.asarray(doc_matrix, dtype=np.float64)
    q_norm = max(float(np.linalg.norm(q)), 1e-12)
    d_norms = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    return (d @ q) / (d_norms * q_norm)
