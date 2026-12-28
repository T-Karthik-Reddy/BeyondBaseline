def chunk_document(doc: dict, chunk_size: int = 80, overlap: int = 16) -> list[dict]:
    """Mutant 2: Only dropped metadata bug remains."""
    text = doc["text"]
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append({"text": piece, "metadata": {}})
        if start + chunk_size >= len(text):
            break
    return chunks
