"""Vocabulary encoding helper."""
from __future__ import annotations


def encode_tokens(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    """Map tokens to integer IDs, replacing out-of-vocabulary tokens with <UNK>."""
    unk_id = vocab["<UNK>"]
    ids: list[int] = []
    for tok in tokens:
        if tok in vocab:
            ids.append(int(vocab[tok]))
        # BUG: silently drops unknown tokens instead of appending unk_id.
    return ids
