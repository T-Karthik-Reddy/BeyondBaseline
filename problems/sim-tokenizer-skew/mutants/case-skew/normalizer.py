"""Text normalization helper (mutant: case-skew)."""
from __future__ import annotations


def normalize_text(text: str, mode: str = "serve") -> str:
    cleaned = " ".join(text.strip().split())
    if mode == "train":
        return cleaned.lower()
    return cleaned
