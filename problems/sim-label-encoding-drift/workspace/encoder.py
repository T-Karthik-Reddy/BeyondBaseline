from __future__ import annotations


class CategoryEncoder:
    """Maps string categories to stable integer IDs >= 0, and unknowns to -1."""

    def __init__(self, unknown_id: int = -1) -> None:
        self.unknown_id = unknown_id
        self.mapping_: dict[str, int] = {}

    def fit(self, values: list[str]) -> "CategoryEncoder":
        unique = sorted(set(values))
        self.mapping_ = {cat: idx for idx, cat in enumerate(unique)}
        return self

    def transform(self, values: list[str]) -> list[int]:
        # BUG 2: maps unseen categories to valid class 0 instead of self.unknown_id (-1).
        return [self.mapping_.get(v, 0) for v in values]

    def fit_transform(self, values: list[str]) -> list[int]:
        return self.fit(values).transform(values)
