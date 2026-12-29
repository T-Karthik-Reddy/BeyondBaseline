from collections import Counter


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(ids: list[int], num_merges: int) -> list[tuple[tuple[int, int], int]]:
    seq = list(ids)
    merges: list[tuple[tuple[int, int], int]] = []
    for k in range(num_merges):
        if len(seq) < 2:
            break
        counts = Counter(zip(seq, seq[1:]))
        best_pair = min(counts.keys(), key=lambda p: (-counts[p], p))
        new_id = 256 + k
        seq = _merge_pair(seq, best_pair, new_id)
        merges.append((best_pair, new_id))
    return merges


def encode(text: str, merges: list[tuple[tuple[int, int], int]]) -> list[int]:
    seq = list(text.encode("utf-8"))
    for pair, new_id in merges:
        seq = _merge_pair(seq, pair, new_id)
    return seq


def decode(ids: list[int], merges: list[tuple[tuple[int, int], int]]) -> str:
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges:
        vocab[new_id] = vocab[a] + vocab[b]
    raw = b"".join(vocab[idx] for idx in ids)
    return raw.decode("utf-8", errors="replace")
