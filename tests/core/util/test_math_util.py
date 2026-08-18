"""Tests for src.core.util.math_util (sigmoid, clip, is_equal_doubles).

Java references:
* core.foundation.util.math.SigmoidFunctionsUtil.sigmoid
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\SigmoidFunctionsUtil.java)
* core.foundation.util.math.MathUtil.clip(double, double, double)
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\MathUtil.java)
* core.foundation.util.math.MathUtil.isEqualDoubles(double, double, double)
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\MathUtil.java)

Only the double-clip overload and ``sigmoid`` are needed by ch2 (see
ch2-analysis.md section 4); ``derSigmoid`` and the int-clip overload are
not exercised by this chapter and are not required here.

``is_equal_doubles`` is a NEW addition needed by chapter 13's
``LaneChangeParameters.isDesiredYPositionReached`` and
``EnvironmentLane.isSameHeadingTimeDerivate``
(``claude/translation/ch13-analysis.md`` section 4) -- a simple absolute-
tolerance equality check, ``abs(a - b) < delta`` with a **strict**
less-than (matching Java exactly, deliberately NOT ``math.isclose``'s
relative-tolerance-by-default semantics).
"""
import math

import pytest

from src.core.util.math_util import clip, is_equal_doubles, sigmoid


def test_sigmoid_at_zero_is_one_half():
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_sigmoid_matches_closed_form():
    for x in (-5.0, -1.0, 0.3, 2.0, 7.5):
        assert sigmoid(x) == pytest.approx(1.0 / (1.0 + math.exp(-x)))


def test_sigmoid_saturates_for_large_magnitude_inputs():
    assert sigmoid(50.0) == pytest.approx(1.0, abs=1e-9)
    assert sigmoid(-50.0) == pytest.approx(0.0, abs=1e-9)


def test_sigmoid_is_point_symmetric_about_zero_point_five():
    for x in (0.5, 2.3, 9.9):
        assert sigmoid(x) + sigmoid(-x) == pytest.approx(1.0)


def test_clip_leaves_in_range_value_unchanged():
    assert clip(0.5, -1.0, 1.0) == pytest.approx(0.5)


def test_clip_clamps_below_minimum():
    assert clip(-5.0, -1.0, 1.0) == pytest.approx(-1.0)


def test_clip_clamps_above_maximum():
    assert clip(5.0, -1.0, 1.0) == pytest.approx(1.0)


def test_clip_at_exact_bounds_is_inclusive():
    assert clip(-1.0, -1.0, 1.0) == pytest.approx(-1.0)
    assert clip(1.0, -1.0, 1.0) == pytest.approx(1.0)


def test_is_equal_doubles_true_for_identical_values():
    assert is_equal_doubles(1.0, 1.0, 0.01) is True


def test_is_equal_doubles_true_within_tolerance():
    assert is_equal_doubles(1.0, 1.005, 0.01) is True


def test_is_equal_doubles_false_outside_tolerance():
    assert is_equal_doubles(1.0, 1.02, 0.01) is False


def test_is_equal_doubles_is_strictly_less_than_not_less_equal():
    """Java's isEqualDoubles uses ``abs(a - b) < delta`` (strict). A
    difference EXACTLY equal to delta must be considered NOT equal --
    do not silently widen this to ``<=``."""
    assert is_equal_doubles(1.0, 1.5, 0.5) is False


def test_is_equal_doubles_does_not_use_relative_tolerance():
    """Guard against accidentally swapping in math.isclose's default
    relative-tolerance semantics, which differ from Java's pure
    absolute-delta check: a huge pair of values with a small absolute
    difference well within delta must compare equal, and a tiny pair of
    values with a difference at/above delta must compare unequal, exactly
    as the absolute-delta formula dictates regardless of magnitude."""
    assert is_equal_doubles(1_000_000.0, 1_000_000.05, 0.1) is True
    assert is_equal_doubles(0.001, 0.003, 0.001) is False


def test_is_equal_doubles_symmetric():
    assert is_equal_doubles(2.0, 2.3, 0.5) == is_equal_doubles(2.3, 2.0, 0.5)


def test_is_equal_doubles_handles_negative_values():
    assert is_equal_doubles(-3.0, -3.0004, 0.001) is True
    assert is_equal_doubles(-3.0, -3.1, 0.001) is False
