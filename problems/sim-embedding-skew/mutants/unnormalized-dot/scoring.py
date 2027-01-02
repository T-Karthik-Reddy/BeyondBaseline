import numpy as np


def score_documents(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query_vec and each row of doc_matrix."""
    q = np.asarray(query_vec, dtype=np.float64)
    d = np.asarray(doc_matrix, dtype=np.float64)
    # BUG: raw dot product without L2 normalization lets large-norm vectors dominate.
    return d @ q
