"""Diagnosis tests proving each of the three tokenization bugs."""
from pipeline import tokenize_for_model


def run_diagnosis():
    vocab = {"<UNK>": 0, "system": 1, "prompt": 2, "hello": 3, "world": 4, "tail": 5}

    # 1. Train and serve normalization must handle casing identically.
    train_ids = tokenize_for_model("HELLO World", vocab, max_len=10, mode="train")
    serve_ids = tokenize_for_model("HELLO World", vocab, max_len=10, mode="serve")
    assert serve_ids == train_ids == [3, 4], f"case skew: train={train_ids}, serve={serve_ids}"

    # 2. Unknown tokens must map to <UNK> (0) instead of being dropped.
    unk_ids = tokenize_for_model("hello mysterious world", vocab, max_len=10, mode="serve")
    assert unk_ids == [3, 0, 4], f"expected <UNK> preserved in sequence, got {unk_ids}"

    # 3. Truncation must happen on the right so the leading prompt header is preserved.
    trunc_ids = tokenize_for_model("system prompt hello world tail", vocab, max_len=3, mode="serve")
    assert trunc_ids == [1, 2, 3], f"expected right truncation keeping header, got {trunc_ids}"


if __name__ == "__main__":
    run_diagnosis()
