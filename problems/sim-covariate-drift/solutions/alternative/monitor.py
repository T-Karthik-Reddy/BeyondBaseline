import numpy as np


class DriftMonitor:
    """Alternative PSI monitor using frozen internal quantile edges and np.bincount."""

    def __init__(self, n_bins: int = 10, eps: float = 1e-6):
        self.n_bins = max(2, int(n_bins))
        self.eps = float(eps)
        self.inner_edges: np.ndarray | None = None
        self.ref_probs: np.ndarray | None = None

    def _bin_probs(self, values: np.ndarray) -> np.ndarray:
        assert self.inner_edges is not None
        finite_mask = np.isfinite(values)
        clean = values[finite_mask]
        bin_ids = np.digitize(clean, self.inner_edges, right=False)
        n_finite_bins = len(self.inner_edges) + 1
        counts = np.bincount(bin_ids, minlength=n_finite_bins).astype(np.float64)
        nan_count = float(np.sum(~finite_mask))
        full = np.append(counts, nan_count)
        return (full + self.eps) / (full.sum() + self.eps * len(full))

    def fit(self, expected: np.ndarray) -> "DriftMonitor":
        arr = np.asarray(expected, dtype=np.float64)
        clean = arr[np.isfinite(arr)]
        if len(clean) == 0:
            self.inner_edges = np.array([0.0], dtype=np.float64)
        else:
            qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
            self.inner_edges = np.unique(np.quantile(clean, qs))
        self.ref_probs = self._bin_probs(arr)
        return self

    def compute_psi(self, actual: np.ndarray) -> float:
        if self.inner_edges is None or self.ref_probs is None:
            raise RuntimeError("DriftMonitor must be fit before compute_psi")
        act_probs = self._bin_probs(np.asarray(actual, dtype=np.float64))
        psi = float(np.sum((act_probs - self.ref_probs) * np.log(act_probs / self.ref_probs)))
        return max(0.0, psi)
