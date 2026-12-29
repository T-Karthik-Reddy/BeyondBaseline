# Top-K & Top-P (Nucleus) Sampling

Implement `filter_distribution(logits, temperature=1.0, top_k=None, top_p=None) -> np.ndarray` using **NumPy** only:

1. **Temperature scaling:** If `temperature <= 0`, return a one-hot vector at `argmax(logits)` (greedy decoding). Otherwise divide logits by `temperature` and apply numerically stable softmax.
2. **Top-K filtering:** If `top_k is not None` and `0 < top_k < len(logits)`, keep only the `top_k` highest-probability tokens (zero out the rest).
3. **Top-P (Nucleus) filtering:** If `top_p is not None` and `0.0 < top_p < 1.0`, sort probabilities descending and keep the **smallest prefix whose cumulative probability is >= `top_p`** (always keep at least the top-1 token even if `p_1 > top_p`).
4. **Renormalize** surviving probabilities so they sum to `1.0`.
