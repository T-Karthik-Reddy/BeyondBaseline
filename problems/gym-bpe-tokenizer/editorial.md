# Editorial: Deterministic Byte-Level BPE

Byte-Pair Encoding (BPE) builds a variable-length subword vocabulary directly from data by repeatedly merging the most frequent adjacent symbol pair. Starting from raw UTF-8 bytes (`0..255`) guarantees zero `<unk>` tokens for any valid Unicode string—emoji, CJK scripts, and arbitrary code snippets decompose cleanly into byte sequences.

## Core Intuition & Math

Given a token sequence `s = [t_0, t_1, ..., t_{n-1}]`, each training step counts adjacent bigrams:

```text
count(a, b) = |{ i : (s[i], s[i+1]) = (a, b) }|
```

It selects the pair `(a*, b*)` maximizing `count(a, b)`, breaking ties deterministically by smallest `(a, b)` lexicographically—i.e., minimizing `(-count[p], p)`. It assigns `new_id = 256 + k`, replaces every **non-overlapping left-to-right** occurrence of `(a*, b*)` with `new_id`, and records `((a*, b*), new_id)` in `merges`. Non-overlapping left-to-right scanning matters on runs like `[a, a, a]`: indices `0..1` merge first, leaving the trailing `a` untouched rather than producing an overlapping match.

## Solution Walkthrough

1. **`train_bpe(ids, num_merges)`**: Copy `ids` so the caller's list is never mutated. In each iteration `k`, stop early if `len(seq) < 2`, count adjacent pairs with `Counter(zip(seq, seq[1:]))` (or a plain dict as in the alternative), pick `min(counts.keys(), key=lambda p: (-counts[p], p))`, rewrite via `_merge_pair`, and append `((a, b), 256 + k)`.
2. **`encode(text, merges)`**: Convert `text` via `list(text.encode("utf-8"))`, then replay every `(pair, new_id)` **in exact learned order**. Do not re-sort by frequency on the input text—merges learned later can depend on token IDs produced by earlier merges.
3. **`decode(ids, merges)`**: Initialize `vocab = {i: bytes([i]) for i in range(256)}`, expand each merge rule as `vocab[new_id] = vocab[a] + vocab[b]`, concatenate `vocab[idx]` for `idx` in `ids`, and decode with `errors="replace"`.

## Complexity

Let `N` be the input byte length and `M` be `num_merges`. Each training iteration scans the current sequence linearly, giving `O(M · N)` worst-case time and `O(N + M)` space. `encode` also runs in `O(M · N)` time by sweeping the sequence once per merge rule. `decode` builds the lookup table in `O(M)` and joins bytes in `O(output_bytes)`.

## Edge Cases & Pitfalls

- **Early termination:** Inputs of length `0` or `1` yield an empty `merges` list.
- **Invalid UTF-8 boundaries:** Truncated or arbitrary token sequences may assemble partial multi-byte UTF-8 code points; `errors="replace"` emits `U+FFFD` instead of raising `UnicodeDecodeError`.
- **Non-deterministic tie-breaking:** Python dicts preserve insertion order, so `max(counts, key=counts.get)` varies with where pairs first appear. Comparing `(-counts[p], p)` guarantees identical merge tables across inputs and platforms.

## Production Lessons

Real tokenizers (`tiktoken`, SentencePiece) avoid `O(M · N)` full rescans by pre-tokenizing with regex rules (preventing merges across spaces or punctuation), maintaining incremental pair counts with a priority queue, and caching encoded word pieces.
