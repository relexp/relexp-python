"""A plain mutable bounded counter.

``reset()`` returns ``count`` to 0 (not ``min_count``). Note: ``empty()``
sets ``max_count=0``, so it is immediately "exceeded" from construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Counter:
    min_count: int = 0
    max_count: int = 2 ** 31 - 1
    count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.max_count < self.min_count:
            raise ValueError("maxCount<minCount")

    @staticmethod
    def empty() -> "Counter":
        return Counter(0, 0)

    @staticmethod
    def of_max_count(max_count: int) -> "Counter":
        return Counter(0, max_count)

    def increase(self) -> None:
        self.count += 1

    def is_exceeded(self) -> bool:
        return self.count >= self.max_count

    def is_not_exceeded(self) -> bool:
        return not self.is_exceeded()

    def is_below_min_count(self) -> bool:
        return self.count < self.min_count

    def reset(self) -> None:
        self.count = 0

    def __str__(self) -> str:
        return str(self.count)
