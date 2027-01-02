"""Vocabulary encoding helper (fixed)."""
from __future__ import annotations


def encode_tokens(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    """Map tokens to integer IDs, replacing out-of-vocabulary tokens with <UNK>."""
    unk_id = int(vocab["<UNK>"])
    return [int(vocab.get(tok, unk_id)) for tok in tokens]
