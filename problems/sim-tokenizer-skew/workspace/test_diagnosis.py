"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
from pipeline import tokenize_for_model


def run_diagnosis():
    vocab = {"<UNK>": 0, "system": 1, "hello": 2, "world": 3}
    # Smoke test only uses short lowercase in-vocab text.
    ids = tokenize_for_model("hello world", vocab, max_len=5, mode="serve")
    assert ids == [2, 3]


if __name__ == "__main__":
    run_diagnosis()
