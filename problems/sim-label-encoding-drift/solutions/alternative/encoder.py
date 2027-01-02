from __future__ import annotations


class CategoryEncoder:
    def __init__(self, unknown_id: int = -1) -> None:
        self.unknown_id = unknown_id
        self.mapping_: dict[str, int] = {}

    def fit(self, values: list[str]) -> "CategoryEncoder":
        self.mapping_ = {}
        for v in sorted(set(values)):
            self.mapping_[v] = len(self.mapping_)
        return self

    def transform(self, values: list[str]) -> list[int]:
        out = []
        for v in values:
            out.append(self.mapping_[v] if v in self.mapping_ else self.unknown_id)
        return out

    def fit_transform(self, values: list[str]) -> list[int]:
        return self.fit(values).transform(values)
