## Hint 1 — Conceptual
Applying merges in the **exact learned order** (not greedy frequency on the target text) is crucial so `encode` matches the vocabulary learned by `train_bpe`.

## Hint 2 — Diagnostic
For non-overlapping left-to-right replacement of `(a, b)` in `"aaa"`, iterate with an index `i`: when `seq[i] == a and seq[i+1] == b`, emit `new_id` and jump `i += 2`; otherwise emit `seq[i]` and `i += 1`.

## Hint 3 — Implementation
For `decode`, build `vocab = {i: bytes([i]) for i in range(256)}`, then for `(a, b), new_id in merges: vocab[new_id] = vocab[a] + vocab[b]`.
