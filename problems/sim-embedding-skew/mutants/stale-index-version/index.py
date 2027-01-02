import numpy as np

from encoders import EncoderV1


class VectorIndex:
    """In-memory vector index storing document texts, embeddings, and encoder version."""

    def __init__(self, docs: list[str], embeddings: np.ndarray, embedding_version: str):
        self.docs = list(docs)
        self.embeddings = np.asarray(embeddings, dtype=np.float64)
        self.embedding_version = str(embedding_version)


def build_index(docs: list[str], encoder) -> VectorIndex:
    """Embed documents with the given encoder and tag the index with its version."""
    # BUG: always encodes with legacy EncoderV1 and tags index as "v1", ignoring `encoder`.
    legacy = EncoderV1(dim=encoder.dim)
    vectors = legacy.encode(docs)
    return VectorIndex(docs=docs, embeddings=vectors, embedding_version=legacy.version)
