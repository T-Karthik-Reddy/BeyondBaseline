import numpy as np


class Retriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        self.chunks = chunks
        raw = np.asarray(embeddings, dtype=np.float64)
        self.embeddings = raw
        self.norms = np.maximum(np.linalg.norm(raw, axis=1), 1e-12)

    def search(self, query_vec: np.ndarray, top_k: int = 2, section: str | None = None) -> list[dict]:
        q = np.asarray(query_vec, dtype=np.float64)
        q_norm = max(float(np.linalg.norm(q)), 1e-12)
        cosines = (self.embeddings @ q) / (self.norms * q_norm)

        filtered = [
            {"score": float(cosines[i]), "text": c["text"], "metadata": dict(c.get("metadata", {}))}
            for i, c in enumerate(self.chunks)
            if section is None or c.get("metadata", {}).get("section") == section
        ]
        filtered.sort(key=lambda item: item["score"], reverse=True)
        return filtered[:top_k]
