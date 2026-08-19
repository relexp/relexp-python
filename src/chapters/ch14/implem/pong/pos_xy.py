"""A plain 2D position. The bound-check helpers use plain ``<=``/``>=``
rather than porting Java's ``MathUtil.isInLimits`` epsilon nudge -- the
nudge is denormal-scale and irrelevant at this chapter's magnitudes.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PosXy:
    x: float
    y: float

    @staticmethod
    def of(x: float, y: float) -> "PosXy":
        return PosXy(x, y)

    @staticmethod
    def zero() -> "PosXy":
        return PosXy(0.0, 0.0)

    def is_x_exceeds(self, x_max: float) -> bool:
        return self.x > x_max

    def y_exceeds(self, y_max: float) -> bool:
        return self.y > y_max

    def y_below_or_equal(self, v: float) -> bool:
        return self.y <= v

    def y_above_or_equal(self, v: float) -> bool:
        return self.y >= v

    def x_below_or_equal(self, v: float) -> bool:
        return self.x <= v

    def x_above_or_equal(self, v: float) -> bool:
        return self.x >= v
