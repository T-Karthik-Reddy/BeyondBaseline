"""Tokenization preprocessing pipeline."""
from __future__ import annotations

from normalizer import normalize_text
from truncator import truncate_ids
from vocab import encode_tokens


def tokenize_for_model(
    text: str,
    vocab: dict[str, int],
    max_len: int,
    mode: str = "serve",
) -> list[int]:
    """Normalize, split, encode, and truncate text for model input."""
    norm = normalize_text(text, mode=mode)
    tokens = norm.split() if norm else []
    ids = encode_tokens(tokens, vocab)
    return truncate_ids(ids, max_len)
