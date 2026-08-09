"""Tests for src.core.util.math_util (sigmoid, clip).

Java references:
* core.foundation.util.math.SigmoidFunctionsUtil.sigmoid
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\SigmoidFunctionsUtil.java)
* core.foundation.util.math.MathUtil.clip(double, double, double)
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\MathUtil.java)

Only the double-clip overload and ``sigmoid`` are needed by ch2 (see
ch2-analysis.md section 4); ``derSigmoid`` and the int-clip overload are
not exercised by this chapter and are not required here.
"""
import math

import pytest

from src.core.util.math_util import clip, sigmoid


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
