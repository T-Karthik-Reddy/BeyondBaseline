def chunk_document(doc: dict, chunk_size: int = 80, overlap: int = 16) -> list[dict]:
    """Split document text into overlapping chunks while preserving metadata."""
    text = doc["text"]
    base_meta = dict(doc.get("metadata", {}))
    step = max(1, chunk_size - overlap)
    chunks = []
    for idx, start in enumerate(range(0, len(text), step)):
        piece = text[start : start + chunk_size].strip()
        if not piece:
            continue
        meta = dict(base_meta)
        meta["chunk_index"] = idx
        chunks.append({
            "text": piece,
            "metadata": meta,
        })
        if start + chunk_size >= len(text):
            break
    return chunks
