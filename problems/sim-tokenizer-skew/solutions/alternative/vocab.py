"""Alternative valid vocabulary encoder with explicit loop."""
from __future__ import annotations


def encode_tokens(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    unk_id = int(vocab["<UNK>"])
    result: list[int] = []
    for tok in tokens:
        if tok in vocab:
            result.append(int(vocab[tok]))
        else:
            result.append(unk_id)
    return result
