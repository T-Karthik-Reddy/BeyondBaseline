"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from encoders import EncoderV1
from index import build_index
from retriever import Retriever


def run_diagnosis():
    docs = [
        "alpha beta gamma delta",
        "epsilon zeta eta theta",
        "iota kappa lambda mu",
    ]
    enc = EncoderV1(dim=8)
    idx = build_index(docs, enc)
    retriever = Retriever(idx, enc)
    hits = retriever.retrieve("alpha beta", top_k=2)

    assert len(hits) == 2
    assert np.isfinite(hits[0]["score"])
    assert hits[0]["doc"] == docs[0]


if __name__ == "__main__":
    run_diagnosis()
