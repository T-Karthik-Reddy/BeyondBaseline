"""Text normalization helper (fixed)."""
from __future__ import annotations


def normalize_text(text: str, mode: str = "serve") -> str:
    """Normalize input text consistently across training and serving."""
    return " ".join(text.strip().split()).lower()
