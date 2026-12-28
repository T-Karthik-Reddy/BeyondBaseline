"""Write checks that PASS on the clean RAG modules and FAIL on each mutant."""
import numpy as np


def check_rag(chunk_document, Retriever, QueryCache):
    doc = {
        "text": "alpha beta gamma delta epsilon zeta eta theta",
        "metadata": {"doc_id": "d1", "section": "policy", "version": 2},
    }
    chunks = chunk_document(doc, chunk_size=24, overlap=6)
    # Starter check only verifies non-empty output (misses all 3 bugs!)
    assert len(chunks) > 0, "Expected at least one chunk"
    _ = (Retriever, QueryCache, np)
