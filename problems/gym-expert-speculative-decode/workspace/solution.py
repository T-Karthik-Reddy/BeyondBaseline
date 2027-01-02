import numpy as np


def accept_probability(p_target, p_draft):
    """Return elementwise acceptance probability min(1, p_target / p_draft)."""
    raise NotImplementedError("Implement accept_probability")


def residual_distribution(p_target: np.ndarray, p_draft: np.ndarray) -> np.ndarray:
    """Return normalize(max(0, p_target - p_draft))."""
    raise NotImplementedError("Implement residual_distribution")


def speculative_verify_sequence(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    draft_tokens: np.ndarray,
    u_accept: np.ndarray,
    u_residual: np.ndarray,
) -> tuple[list[int], int]:
    """Verify K draft tokens with exact rejection sampling and bonus token."""
    raise NotImplementedError("Implement speculative_verify_sequence")
