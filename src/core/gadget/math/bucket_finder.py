"""Maps a continuous value to a discrete bucket index within a bounded interval.

``closed`` covers ``[low, high]``; ``open_closed`` covers ``(low, high]``.
Values outside the interval map to ``None``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BucketFinder:
    """Divides ``[low, high]`` (or ``(low, high]``) into fixed-size buckets."""

    low: float
    high: float
    bucket_size: float
    lower_inclusive: bool = True

    def __post_init__(self) -> None:
        if self.bucket_size <= 0:
            raise ValueError("Bucket size must be greater than 0")

    @classmethod
    def closed(cls, low: float, high: float, bucket_size: float) -> "BucketFinder":
        """``[low, high]`` -- both endpoints included."""
        return cls(low, high, bucket_size, lower_inclusive=True)

    @classmethod
    def open_closed(cls, low: float, high: float, bucket_size: float) -> "BucketFinder":
        """``(low, high]`` -- lower endpoint excluded, upper included."""
        return cls(low, high, bucket_size, lower_inclusive=False)

    def get_bucket(self, value: float) -> int | None:
        """Returns the bucket index for ``value``, or ``None`` if out of range."""
        if not self._contains(value):
            return None
        if math.isinf(self.low):
            # Unbounded-below range: every finite value collapses to one bucket
            # (see module docstring for why this can't be a literal port).
            return 0
        return math.floor((value - self.low) / self.bucket_size)

    def _contains(self, value: float) -> bool:
        lower_ok = value > self.low if not self.lower_inclusive else value >= self.low
        return lower_ok and value <= self.high
