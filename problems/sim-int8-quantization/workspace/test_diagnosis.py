"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from ops import roundtrip


def run_diagnosis():
    # Centered symmetric tensor with zero_point=0 and no outliers.
    x = np.linspace(-1.0, 1.0, 9)
    x_hat, scale, zp = roundtrip(x, symmetric=True)
    assert zp == 0
    assert np.allclose(x_hat, x, atol=0.05)


if __name__ == "__main__":
    run_diagnosis()
