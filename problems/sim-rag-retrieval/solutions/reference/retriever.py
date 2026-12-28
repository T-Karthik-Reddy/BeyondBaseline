import numpy as np


def _l2_normalize(mat: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=axis, keepdims=True)
    return mat / np.maximum(norms, eps)


class Retriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        self.chunks = chunks
        emb = np.asarray(embeddings, dtype=np.float64)
        self.embeddings = _l2_normalize(emb, axis=-1)

    def search(self, query_vec: np.ndarray, top_k: int = 2, section: str | None = None) -> list[dict]:
        q = np.asarray(query_vec, dtype=np.float64)
        q_norm = _l2_normalize(q, axis=-1)
        scores = self.embeddings @ q_norm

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
