import numpy as np


def check_rag(chunk_document, Retriever, QueryCache):
    # 1. Metadata preservation check
    doc = {
        "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa",
        "metadata": {"doc_id": "d42", "section": "security", "version": 3},
    }
    chunks = chunk_document(doc, chunk_size=24, overlap=6)
    assert len(chunks) > 0, "Expected non-empty chunks"
    for ch in chunks:
        meta = ch.get("metadata", {})
        assert meta.get("doc_id") == "d42" and meta.get("section") == "security" and meta.get("version") == 3, (
            f"Metadata dropped during chunking: {meta}"
        )

    # 2. L2 embedding normalization check
    test_chunks = [
        {"text": "aligned", "metadata": {"section": "a"}},
        {"text": "high norm distractor", "metadata": {"section": "a"}},
    ]
    embeddings = np.array([[1.0, 0.0], [10.0, 100.0]], dtype=np.float64)
    ret = Retriever(test_chunks, embeddings)
    res = ret.search(np.array([2.0, 0.0]), top_k=1, section="a")
    assert len(res) == 1 and res[0]["text"] == "aligned", "High-norm unnormalized vector outranked exact direction match"
    assert abs(res[0]["score"] - 1.0) < 1e-6, f"Expected cosine score ~1.0, got {res[0]['score']}"

    # 3. Bounded cache eviction check
    cache = QueryCache(max_size=8)
    for i in range(40):
        cache.put(f"q_{i}", i)
    assert len(cache) <= 8, f"Cache grew unbounded to {len(cache)} > 8"
