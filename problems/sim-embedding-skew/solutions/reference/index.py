import numpy as np


class VectorIndex:
    """In-memory vector index storing document texts, embeddings, and encoder version."""

    def __init__(self, docs: list[str], embeddings: np.ndarray, embedding_version: str):
        self.docs = list(docs)
        self.embeddings = np.asarray(embeddings, dtype=np.float64)
        self.embedding_version = str(embedding_version)


def build_index(docs: list[str], encoder) -> VectorIndex:
    """Embed documents with the given encoder and tag the index with its version."""
    vectors = encoder.encode(docs)
    return VectorIndex(docs=docs, embeddings=vectors, embedding_version=encoder.version)
