"""Vocabulary encoding helper (mutant: drop-unk)."""
from __future__ import annotations


def encode_tokens(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    ids: list[int] = []
    for tok in tokens:
        if tok in vocab:
            ids.append(int(vocab[tok]))
    return ids
