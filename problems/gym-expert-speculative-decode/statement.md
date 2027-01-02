# Speculative Decoding Rejection Sampling

Speculative decoding accelerates autoregressive LLM inference by proposing `K` draft tokens with a small draft model `q = p_draft` and verifying all `K` positions in parallel with the large target model `p = p_target`. Exact rejection sampling guarantees that the emitted token distribution is **mathematically identical** to sampling directly from `p_target`.

Implement three functions in **NumPy** only.

## 1. `accept_probability(p_target, p_draft)`
- Inputs: 1D probability vectors (or matching float values) with `p_target >= 0`, `p_draft >= 0`.
- Return elementwise acceptance probability:
  - `min(1.0, p_target / p_draft)` when `p_draft > 0`
  - `1.0` when `p_draft == 0` and `p_target > 0`
  - `0.0` when `p_draft == 0` and `p_target == 0`
- Preserve float array output of the same shape (or float scalar if inputs are scalar).

## 2. `residual_distribution(p_target, p_draft)`
- Inputs: 1D arrays `p_target` and `p_draft` of identical shape `(V,)`.
- Raise `ValueError` if shapes differ, inputs are not 1D, contain negative values, or fail to sum to 1 within `1e-5`.
- Compute `r = np.maximum(0.0, p_target - p_draft)`.
- If `r.sum() <= 1e-12` (distributions are identical), return a normalized copy of `p_target`.
- Otherwise return `r / r.sum()`.

## 3. `speculative_verify_sequence(target_probs, draft_probs, draft_tokens, u_accept, u_residual)`
Verify a draft block of `K` tokens using provided uniform random draws in `[0, 1)` for deterministic testing:
- `target_probs`: shape `(K + 1, V)` — rows `0..K-1` verify the draft tokens; row `K` is the bonus distribution if all `K` draft tokens are accepted.
- `draft_probs`: shape `(K, V)` — draft distributions for positions `0..K-1`.
- `draft_tokens`: length `K` integer token IDs in `[0, V)`.
- `u_accept`: length `K` uniform floats in `[0, 1)`.
- `u_residual`: length `K + 1` uniform floats in `[0, 1)` used for inverse-CDF sampling (`np.searchsorted(np.cumsum(probs), u, side="right")`, clamped to `V - 1`).

For `i = 0, ..., K - 1`:
1. Compute `alpha = min(1.0, p_target[t] / p_draft[t])` where `t = draft_tokens[i]`.
2. If `u_accept[i] < alpha`: accept `t` and continue.
3. Otherwise: reject `t`, sample a replacement token from `residual_distribution(p_target, p_draft)` using `u_residual[i]`, append it, and **stop** immediately.

If all `K` draft tokens are accepted:
- Sample one bonus token from `target_probs[K]` using `u_residual[K]` and append it.

Return `(emitted_tokens, num_accepted)` where `emitted_tokens` is a Python `list[int]` (length `num_accepted + 1`) and `num_accepted` is a plain Python `int` in `[0, K]`.

## What is tested
- Exact elementwise `accept_probability` including zero-probability edge cases.
- Exact `residual_distribution` (including identical distributions and `ValueError` on invalid inputs).
- Deterministic multi-token verification for immediate rejection, partial acceptance, and full acceptance with bonus token.
- Exact distribution preservation: across 20,000 simulated single-step draws (and exact analytical marginal), the emitted distribution matches `p_target` closely.
