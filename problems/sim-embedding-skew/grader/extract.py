import json

import numpy as np

from encoders import EmbeddingVersionMismatchError, EncoderV1, EncoderV2
from index import VectorIndex, build_index
from retriever import Retriever
from scoring import score_documents


def run_extract(seed: int = 905):
    docs = [
        "refund policy thirty days",
        "neural transformer attention layer",
        "postgres index vacuum maintenance",
        "kubernetes cluster ingress gateway",
    ]
    enc_v1 = EncoderV1(dim=8)
    enc_v2 = EncoderV2(dim=8)

    # 1. Index built with v2 must store v2 embeddings and tag version="v2".
    idx_v2 = build_index(docs, enc_v2)
    expected_v2 = enc_v2.encode(docs)
    index_version_ok = bool(idx_v2.embedding_version == "v2")
    index_vectors_ok = bool(
        idx_v2.embeddings.shape == expected_v2.shape
        and np.allclose(idx_v2.embeddings, expected_v2, atol=1e-10)
    )

    # 2. Scoring must be L2-normalized cosine similarity invariant to vector scale.
    rng = np.random.default_rng(seed)
    q = rng.normal(size=8)
    q_unit = q / np.linalg.norm(q)
    ortho = rng.normal(size=8)
    ortho = ortho - np.dot(ortho, q_unit) * q_unit
    ortho = ortho / np.linalg.norm(ortho)

    d_mat = np.stack([
        0.2 * q_unit,                  # aligned, tiny norm -> cosine 1.0
        50.0 * (0.1 * q_unit + 0.995 * ortho),  # nearly orthogonal, huge norm -> cosine ~0.1
    ], axis=0)
    scores = score_documents(3.0 * q_unit, d_mat)
    cosine_ok = bool(
        np.isclose(scores[0], 1.0, atol=1e-6)
        and scores[0] > scores[1]
        and float(np.max(np.abs(scores))) <= 1.0 + 1e-6
    )

    # 3. Retriever version guard raises EmbeddingVersionMismatchError on v1 vs v2.
    idx_v1 = VectorIndex(docs=docs, embeddings=enc_v1.encode(docs), embedding_version="v1")
    r_bad = Retriever(idx_v1, enc_v2)
    guard_raised = False
    try:
        r_bad.retrieve("refund policy", top_k=2)
    except EmbeddingVersionMismatchError:
        guard_raised = True

    # 4. End-to-end v2 retrieval returns exact matching doc at rank 1.
    r_good = Retriever(idx_v2, enc_v2)
    hits = r_good.retrieve("refund policy", top_k=2)
    top_doc_ok = bool(hits and hits[0]["doc"] == docs[0] and hits[0]["score"] <= 1.0 + 1e-6)

    return {
        "index_version_ok": index_version_ok,
        "index_vectors_ok": index_vectors_ok,
        "index_version": idx_v2.embedding_version,
        "cosine_ok": cosine_ok,
        "scores": [float(s) for s in scores],
        "guard_raised": guard_raised,
        "top_doc_ok": top_doc_ok,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
