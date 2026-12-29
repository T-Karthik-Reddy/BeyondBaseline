# Byte-Pair Encoding (BPE) Tokenizer

Implement a minimal deterministic **BPE** tokenizer in pure Python:

1. `train_bpe(ids: list[int], num_merges: int) -> list[tuple[tuple[int, int], int]]`
   - Repeatedly count all adjacent pairs `(a, b)` in the current sequence `ids`.
   - Stop early if no adjacent pairs exist.
   - Pick the **most frequent pair**; break ties deterministically by picking the **lexicographically smallest pair** `(a, b)`.
   - Assign the next new token ID starting at `256` (`256, 257, ...`), replace all non-overlapping left-to-right occurrences of `(a, b)` with `new_id`, and append `((a, b), new_id)` to `merges`.
2. `encode(text: str, merges: list[tuple[tuple[int, int], int]]) -> list[int]`
   - Start from UTF-8 byte values `list(text.encode("utf-8"))`.
   - Apply merges **in the exact learned order**.
3. `decode(ids: list[int], merges: list[tuple[tuple[int, int], int]]) -> str`
   - Expand merged IDs back down to raw bytes and decode with UTF-8 (`errors="replace"`).
