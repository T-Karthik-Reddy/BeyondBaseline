import numpy as np


class Retriever:
    """Mutant 1: Only missing embedding normalization bug remains."""

    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings, dtype=np.float64)

    def search(self, query_vec: np.ndarray, top_k: int = 2, section: str | None = None) -> list[dict]:
        q = np.asarray(query_vec, dtype=np.float64)
        scores = self.embeddings @ q
        candidates = []
        for i, chunk in enumerate(self.chunks):
            if section is not None and chunk.get("metadata", {}).get("section") != section:
                continue
            candidates.append((float(scores[i]), chunk))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"score": s, "text": c["text"], "metadata": dict(c.get("metadata", {}))}
            for s, c in candidates[:top_k]
        ]
