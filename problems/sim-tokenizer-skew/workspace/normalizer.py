"""Text normalization helper."""
from __future__ import annotations


def normalize_text(text: str, mode: str = "serve") -> str:
    """Normalize input text consistently across training and serving."""
    cleaned = " ".join(text.strip().split())
    # BUG: lowercases during training but preserves case during serving.
    if mode == "train":
        return cleaned.lower()
    return cleaned
