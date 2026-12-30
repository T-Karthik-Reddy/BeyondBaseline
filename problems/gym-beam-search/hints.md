## Hint 1: Conceptual
Keep two lists: live sequences that can still grow, and finished ones. The length penalty is only for choosing the winner. Inside the beam, compare plain totals.

## Hint 2: Diagnostic
Three quick tests: `beam_size=1` must match greedy decoding, a very large beam must find the best sequence of all, and `step_fn` must never see a sequence that contains `eos`.

## Hint 3: Implementation
Store candidates as `(-total, tokens)`. Python then sorts them by the highest total first and by the smaller token list on a tie, so `sorted(pool)[:beam_size]` is step 2.
