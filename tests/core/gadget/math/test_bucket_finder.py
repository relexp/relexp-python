"""Tests for src.core.gadget.math.bucket_finder.BucketFinder.

Java reference: core.foundation.gadget.math.BucketFinder
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\BucketFinder.java)

Java uses Guava ``Range`` objects (``Range.closed``, ``Range.openClosed``)
to describe the valid interval. This translation exposes that as two
named factory constructors instead of porting Guava's ``Range`` type:

    BucketFinder.closed(low, high, bucket_size)       # [low, high]
    BucketFinder.open_closed(low, high, bucket_size)  # (low, high]

``get_bucket(value)`` returns ``int | None`` (Python's natural analogue of
Java's ``Optional<Integer>``): ``None`` when the value is outside the
range, otherwise ``floor((value - low) / bucket_size)``.

Chapter 2 uses this in two ways worth regression-testing directly:

* ``FitterFunctionFactory`` builds ``BucketFinder.closed(-range, range,
  deltaX)`` -- this is exactly what ``TestFunctionFitter`` (translated in
  tests/chapters/ch2/test_function_fitter.py) relies on to get 3 distinct
  buckets for inputs -10, 0, 10 with range=10, deltaX=1.
* ``FitterSingleParameter`` builds ``BucketFinder.open_closed(-inf, inf,
  1)`` to get a single "infinite" bucket regardless of input value.

IMPORTANT translation note (do not literally port this): Java's
``BucketFinder.getBucket`` computes the index as
``(int) ((value - range.lowerEndpoint()) / bucketSize)``. When
``lowerEndpoint()`` is ``-Infinity``, ``value - (-Infinity)`` is
``+Infinity`` for *any* finite value, and Java's ``(int)`` cast of
``+Infinity`` silently saturates to ``Integer.MAX_VALUE`` -- so every
finite value happens to map to the same bucket index (``Integer.MAX_VALUE``,
*not* 0, despite what some prose descriptions of this chapter say).
Python's ``int()``/``math.floor()`` raise ``OverflowError`` on infinite
input, so this exact trick cannot be ported literally. The *meaningful*
behavior to preserve is only "all finite values map to the same single
bucket" -- the tests below assert that property, not a specific index, so
any correct implementation (e.g. special-casing an infinite lower bound)
satisfies them.
"""
import pytest

from src.core.gadget.math.bucket_finder import BucketFinder


def test_closed_range_bucket_indices_match_function_fitter_regression():
    """Mirrors the bucket layout used by FitterFunctionFactory for the
    default FittingParameters (range=10, deltaX=1): TestFunctionFitter
    trains samples at x = -10, 0, 10 and expects 3 distinct buckets."""
    finder = BucketFinder.closed(-10.0, 10.0, 1.0)
    assert finder.get_bucket(-10.0) == 0
    assert finder.get_bucket(0.0) == 10
    assert finder.get_bucket(10.0) == 20
    assert len({finder.get_bucket(-10.0), finder.get_bucket(0.0), finder.get_bucket(10.0)}) == 3


def test_closed_range_bucket_index_uses_floor_within_a_bucket():
    finder = BucketFinder.closed(0.0, 10.0, 2.0)
    assert finder.get_bucket(0.0) == 0
    assert finder.get_bucket(1.9) == 0
    assert finder.get_bucket(2.0) == 1
    assert finder.get_bucket(3.9) == 1


def test_closed_range_out_of_range_returns_none():
    finder = BucketFinder.closed(-10.0, 10.0, 1.0)
    assert finder.get_bucket(10.0001) is None
    assert finder.get_bucket(-10.0001) is None


def test_closed_range_includes_both_endpoints():
    finder = BucketFinder.closed(-10.0, 10.0, 1.0)
    assert finder.get_bucket(-10.0) is not None
    assert finder.get_bucket(10.0) is not None


def test_open_closed_range_excludes_lower_endpoint():
    finder = BucketFinder.open_closed(0.0, 10.0, 1.0)
    assert finder.get_bucket(0.0) is None
    assert finder.get_bucket(0.0001) is not None
    assert finder.get_bucket(10.0) is not None


def test_open_closed_infinite_range_maps_every_finite_value_to_one_bucket():
    """FitterSingleParameter's use case: BucketFinder.open_closed(-inf,
    inf, 1) must behave as a single scalar memory cell regardless of the
    input value used to reach it."""
    finder = BucketFinder.open_closed(float("-inf"), float("inf"), 1.0)
    values = [0.0, 5.5, -1000.0, 1_000_000.0, -0.001]
    buckets = [finder.get_bucket(v) for v in values]
    assert all(b is not None for b in buckets)
    assert len(set(buckets)) == 1


def test_bucket_size_must_be_positive():
    with pytest.raises(ValueError):
        BucketFinder.closed(-10.0, 10.0, 0.0)
    with pytest.raises(ValueError):
        BucketFinder.closed(-10.0, 10.0, -1.0)
