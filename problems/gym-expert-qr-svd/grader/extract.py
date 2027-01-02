import json
import numpy as np
import solution


def _list(a):
    return np.asarray(a, dtype=np.float64).tolist()


def run_extract(seed: int = 925):
    rng = np.random.default_rng(seed)

    # Case 1: tall random rectangular matrix
    A = rng.normal(size=(12, 6))
    A_orig = A.copy()
    Q, R = solution.modified_gram_schmidt(A)
    b = rng.normal(size=(12,))
    x_ls = solution.qr_least_squares(A, b)

    # Case 2: ill-conditioned Vandermonde matrix (tests MGS vs CGS stability)
    t = np.linspace(0.0, 1.0, 14)
    V = np.vander(t, N=6, increasing=True)
    Qv, Rv = solution.modified_gram_schmidt(V)
    bv = np.sin(2.0 * np.pi * t) + 0.01 * rng.normal(size=t.shape)
    xv = solution.qr_least_squares(V, bv)

    # Case 3: direct back_substitution test
    R_test = np.triu(rng.normal(size=(5, 5)))
    np.fill_diagonal(R_test, np.array([2.5, -1.8, 3.2, 0.9, 4.1]))
    y_test = rng.normal(size=(5,))
    x_bs = solution.back_substitution(R_test, y_test)

    # Error handling tests
    bad_raised = True
    try:
        # Rank-deficient matrix (col 2 == col 0 + col 1)
        A_rd = rng.normal(size=(8, 3))
        A_rd[:, 2] = A_rd[:, 0] + A_rd[:, 1]
        solution.modified_gram_schmidt(A_rd)
        bad_raised = False
    except ValueError:
        pass
    try:
        # Wide matrix (m < n)
        solution.modified_gram_schmidt(rng.normal(size=(3, 5)))
        bad_raised = False
    except ValueError:
        pass
    try:
        # Zero diagonal in back_substitution
        R_bad = np.eye(3)
        R_bad[1, 1] = 0.0
        solution.back_substitution(R_bad, np.ones(3))
        bad_raised = False
    except ValueError:
        pass

    return {
        "Q": _list(Q),
        "R": _list(R),
        "x_ls": _list(x_ls),
        "Qv": _list(Qv),
        "Rv": _list(Rv),
        "xv": _list(xv),
        "x_bs": _list(x_bs),
        "unchanged": bool(np.array_equal(A, A_orig)),
        "bad_raised": bool(bad_raised),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
