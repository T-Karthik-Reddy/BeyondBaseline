# Editorial: Beam Search with Length Penalty

Greedy decoding commits to the highest-probability token at each step, which can trap a sequence in a locally optimal prefix whose total probability is worse than a slightly weaker opening followed by much stronger tokens. **Beam search** keeps a fixed frontier of `beam_size` partial hypotheses, trading linear decode cost for substantially better global sequences.

## Core Algorithm and Exact Walkthrough

In `reference.py`, every hypothesis is stored as `(-total_log_prob, tokens)`. Negating the cumulative log-probability turns maximization into minimization **and** aligns tie-breaking cleanly with Python tuple ordering: smaller cost wins first, and on exact ties the lexicographically smaller `tokens` list wins automatically.

Each decoding iteration (up to `max_len`):
1. **Expand into a single shared pool:** For every live hypothesis, call `step_fn([bos] + tokens)`. Skip any token whose log-probability is `-math.inf` (impossible transitions). Append `(cost - float(log_prob), tokens + [token])` to one shared `pool`.
2. **Prune globally:** Keep the top `beam_size` entries via `sorted(pool)[:beam_size]` (or `heapq.nsmallest(beam_size, options, key=rank)` in `alternative.py`, which avoids sorting the entire pool when `beam_size` is small relative to `beam_size × V`).
3. **Separate finished from live:** Any kept candidate ending in `eos` moves to `finished` and is never expanded again. Remaining entries stay in `live`. Stop early if `live` is empty.
4. **Apply length normalization at selection time:** Score every candidate in `finished + live` using `total_log_prob / (len(tokens) ** alpha)` and return the winner (without `bos`, including `eos` if generated). Note that `len(tokens)` counts `eos`.

## Why Length Penalty Matters

Because log-probabilities are non-positive (`log p <= 0`), every extra token lowers the raw cumulative sum. With `alpha = 0.0`, beam search systematically favors short, abrupt outputs. Increasing `alpha` toward `1.0` compares average log-probability per token instead, letting longer, more complete sequences compete fairly.

## Complexity, Edge Cases, and Failure Modes

With vocabulary size `V`, beam width `B`, and max length `L`, decoding performs at most `O(L * B)` calls to `step_fn` and evaluates `O(L * B * V)` transitions. Classic bugs include:
- **Per-beam pruning instead of global pooling:** Keeping top-k children per beam lets a terrible prefix occupy a beam slot forever.
- **Continuing after `eos`:** Extending finished sequences wastes budget and degrades their probability with meaningless trailing tokens.
- **Returning early on the first `eos`:** A sequence finishing a step or two later can still beat it once length normalization is applied.
- **Dropping live hypotheses at `max_len`:** If no hypothesis emits `eos`, `finished` is empty and omitting `live` crashes or returns nothing.

## Production Lessons

Beam search excels on constrained, high-precision tasks like machine translation and ASR where a single strong answer exists. In open-ended generation, maximizing exact sequence likelihood often produces safe, repetitive phrasing—which is why modern chat models pair temperature scaling with top-k or nucleus (top-p) sampling instead.
