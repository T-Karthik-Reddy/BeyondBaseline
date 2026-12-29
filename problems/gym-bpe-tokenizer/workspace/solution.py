def train_bpe(ids: list[int], num_merges: int) -> list[tuple[tuple[int, int], int]]:
    # TODO: iteratively merge most frequent adjacent pair (tie-break smallest pair)
    return []


def encode(text: str, merges: list[tuple[tuple[int, int], int]]) -> list[int]:
    # TODO: convert to UTF-8 bytes and apply learned merges in order
    return list(text.encode("utf-8"))


def decode(ids: list[int], merges: list[tuple[tuple[int, int], int]]) -> str:
    # TODO: expand merged token IDs back to UTF-8 string
    return ""
