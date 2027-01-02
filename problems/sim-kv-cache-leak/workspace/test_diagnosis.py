"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from decoder import RequestDecoder


def run_diagnosis():
    decoder = RequestDecoder(max_len=16, dim=8, seed=0)
    out = decoder.decode([1, 2, 3], max_new_tokens=1)

    assert len(out["generated"]) == 1
    assert out["final_logits"].shape == (32,)
    assert np.all(np.isfinite(out["final_logits"]))


if __name__ == "__main__":
    run_diagnosis()
