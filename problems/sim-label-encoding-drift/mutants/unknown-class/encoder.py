from __future__ import annotations


class CategoryEncoder:
    def __init__(self, unknown_id: int = -1) -> None:
        self.unknown_id = unknown_id
        self.mapping_: dict[str, int] = {}

    def fit(self, values: list[str]) -> "CategoryEncoder":
        unique = sorted(set(values))
        self.mapping_ = {cat: idx for idx, cat in enumerate(unique)}
        return self

    def transform(self, values: list[str]) -> list[int]:
        # MUTANT: maps unknown category to valid class 0
        return [self.mapping_.get(v, 0) for v in values]

    def fit_transform(self, values: list[str]) -> list[int]:
        return self.fit(values).transform(values)
