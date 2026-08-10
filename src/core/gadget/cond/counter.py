"""A plain mutable bounded counter.

Java reference: core.foundation.gadget.cond.Counter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\cond\\Counter.java)

``count`` starts at 0; ``min_count``/``max_count`` bound it.
``increase()`` (count += 1), ``reset()`` (back to 0, NOT ``min_count``),
``is_exceeded()``/``is_not_exceeded()`` (``count >= max_count``),
``is_below_min_count()`` (``count < min_count``), ``of_max_count(max)``
(``Counter(0, max)``), ``empty()`` (``Counter(0, 0)``).

Note the verified Java quirk (ch4-analysis.md section 10): ``empty()``
has ``max_count=0``, so it is IMMEDIATELY "exceeded" from construction --
not an unbounded counter, despite the name. Its only Java use site
(``TestStartStateSupplierRoadXPos1AnyLane``) uses it purely as a plain
tally and never consults ``is_exceeded()``, so the quirk is latent there.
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
