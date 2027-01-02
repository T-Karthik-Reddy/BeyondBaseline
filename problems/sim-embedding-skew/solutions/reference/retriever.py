import numpy as np

from encoders import EmbeddingVersionMismatchError
from scoring import score_documents


class Retriever:
    """Top-k retriever coupling a VectorIndex with a query encoder."""

    def __init__(self, index, encoder):
        self.index = index
        self.encoder = encoder

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k matching documents ranked by cosine similarity."""
        if self.index.embedding_version != self.encoder.version:
            raise EmbeddingVersionMismatchError(
                f"Index embedding version {self.index.embedding_version!r} does not match "
                f"query encoder version {self.encoder.version!r}"
            )
        q_vec = self.encoder.encode([query])[0]
        scores = score_documents(q_vec, self.index.embeddings)
        order = np.argsort(-scores, kind="stable")[: min(int(top_k), len(self.index.docs))]
        return [
            {"doc": self.index.docs[int(i)], "score": float(scores[int(i)]), "index": int(i)}
            for i in order
        ]
