"""Maps a continuous value to a discrete bucket index within a bounded interval.

Java reference: core.foundation.gadget.math.BucketFinder
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\BucketFinder.java)

The Java class is built around Guava's ``Range`` (``Range.closed`` /
``Range.openClosed``). Rather than porting Guava's ``Range`` type, this
translation exposes the two shapes chapter 2 actually needs as named
factory constructors:

* :meth:`BucketFinder.closed` -- interval ``[low, high]`` (both endpoints
  included), used by ``FitterFunctionFactory`` to bucket a bounded range.
* :meth:`BucketFinder.open_closed` -- interval ``(low, high]`` (lower
  endpoint excluded), used by ``FitterSingleParameter`` with
  ``low=-inf, high=inf`` to get a single "infinite" bucket regardless of
  input value.

Values outside the interval have no bucket, mirrored here as ``None``
(the natural Python analogue of Java's ``Optional<Integer>``).

Java computes the bucket index as
``(int) ((value - range.lowerEndpoint()) / bucketSize)``. For any value
actually inside the range, ``value - lowerEndpoint`` is non-negative, so
this truncating cast is equivalent to a floor division -- this
translation uses ``math.floor`` directly.

When the lower endpoint is ``-Infinity`` (the ``FitterSingleParameter``
case), Java's ``(int)`` cast of ``Double.POSITIVE_INFINITY`` silently
saturates to ``Integer.MAX_VALUE``, so every finite value happens to land
on the same bucket index. Python raises ``OverflowError`` on
``math.floor(inf)``, so that trick cannot be ported literally; instead
this case is special-cased to return a single fixed bucket (``0``) for
every value inside the range, which preserves the only behavior that
matters: all finite values collapse into one bucket.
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
