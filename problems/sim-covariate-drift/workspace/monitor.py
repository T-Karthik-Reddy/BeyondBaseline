import numpy as np


class DriftMonitor:
    def __init__(self, n_bins: int = 10, eps: float = 1e-6):
        self.n_bins = max(2, int(n_bins))
        self.eps = float(eps)
        self.bin_edges: np.ndarray | None = None
        self.ref_probs: np.ndarray | None = None

    def fit(self, expected: np.ndarray) -> "DriftMonitor":
        arr = np.asarray(expected, dtype=np.float64)
        clean = arr[np.isfinite(arr)]
        if len(clean) == 0:
            self.bin_edges = np.array([-np.inf, np.inf], dtype=np.float64)
            self.ref_probs = np.array([0.5, 0.5], dtype=np.float64)
            return self

        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        inner = np.unique(np.quantile(clean, qs[1:-1]))
        self.bin_edges = np.concatenate(([-np.inf], inner, [np.inf]))
        counts, _ = np.histogram(clean, bins=self.bin_edges)
        nan_count = float(np.sum(~np.isfinite(arr)))
        full_counts = np.append(counts.astype(np.float64), nan_count)
        self.ref_probs = (full_counts + self.eps) / (np.sum(full_counts) + self.eps * len(full_counts))
        return self

    def compute_psi(self, actual: np.ndarray) -> float:
        if self.bin_edges is None or self.ref_probs is None:
            raise RuntimeError("DriftMonitor must be fit before compute_psi")

        arr = np.asarray(actual, dtype=np.float64)
        # BUG: drops NaNs silently and recomputes quantile edges on `actual` instead of using self.bin_edges!
        clean = arr[np.isfinite(arr)]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        bad_edges = np.unique(np.quantile(clean, qs))
        counts, _ = np.histogram(clean, bins=bad_edges)
        act_probs = counts.astype(np.float64) / max(1.0, float(np.sum(counts)))
        ref_slice = self.ref_probs[: len(act_probs)]
        return float(np.sum((act_probs - ref_slice) * np.log(act_probs / ref_slice)))
