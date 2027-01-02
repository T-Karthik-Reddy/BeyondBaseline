import json

from pipeline import tokenize_for_model


def run_extract(seed: int = 908):
    vocab = {
        "<UNK>": 0,
        "system": 1,
        "policy": 2,
        "answer": 3,
        "concisely": 4,
        "user": 5,
        "query": 6,
        "alpha": 7,
        "beta": 8,
    }
    max_len = 4 + (seed % 2)
    return {
        "max_len": max_len,
        "case_train": tokenize_for_model("SYSTEM Policy Alpha", vocab, max_len=10, mode="train"),
        "case_serve": tokenize_for_model("SYSTEM Policy Alpha", vocab, max_len=10, mode="serve"),
        "unk_seq": tokenize_for_model("system unknownword alpha beta", vocab, max_len=10, mode="serve"),
        "long_seq": tokenize_for_model("system policy answer concisely user query alpha beta", vocab, max_len=max_len, mode="serve"),
        "zero_len": tokenize_for_model("system policy", vocab, max_len=0, mode="serve"),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
