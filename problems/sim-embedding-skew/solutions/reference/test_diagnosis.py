import numpy as np

from encoders import EmbeddingVersionMismatchError, EncoderV1, EncoderV2
from index import VectorIndex, build_index
from retriever import Retriever
from scoring import score_documents


def run_diagnosis():
    docs = [
        "neural network training loss",
        "vector database embedding index",
        "kubernetes pod autoscaling policy",
    ]
    enc_v1 = EncoderV1(dim=8)
    enc_v2 = EncoderV2(dim=8)

    # 1. build_index must embed with the supplied encoder (v2), not legacy v1.
    idx_v2 = build_index(docs, enc_v2)
    assert idx_v2.embedding_version == "v2", f"expected index version 'v2', got {idx_v2.embedding_version!r}"
    assert np.allclose(idx_v2.embeddings, enc_v2.encode(docs)), "index embeddings do not match EncoderV2 output"

    # 2. score_documents must L2-normalize vectors (cosine similarity, not raw dot product).
    q = np.array([1.0, 0.0, 0.0, 0.0])
    d = np.array([
        [100.0, 1000.0, 0.0, 0.0],  # huge norm, poor direction
        [0.5, 0.0, 0.0, 0.0],       # small norm, exact direction
    ])
    scores = score_documents(q, d)
    assert scores[1] > scores[0] and np.isclose(scores[1], 1.0, atol=1e-6), (
        f"unnormalized dot product dominated cosine similarity: {scores}"
    )

    # 3. Retriever must reject mismatched index/encoder versions.
    idx_v1 = VectorIndex(docs=docs, embeddings=enc_v1.encode(docs), embedding_version="v1")
    r_mismatch = Retriever(idx_v1, enc_v2)
    raised = False
    try:
        r_mismatch.retrieve("vector database", top_k=2)
    except EmbeddingVersionMismatchError:
        raised = True
    assert raised, "Retriever did not raise EmbeddingVersionMismatchError on v1/v2 mismatch"


if __name__ == "__main__":
    run_diagnosis()
