"""Tests for src.chapters.ch9.factory.train_data_linear_fitter_factory.

Java reference: chapters.ch9.factory.TrainDataLinearFitterFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\factory\\TrainDataLinearFitterFactory.java).

No Java test exists for this factory (ch9-analysis.md section 7); added
here per this agent's "add small tests when important behavior is
insufficiently covered" mandate, since it supplies RunnerLinearFitter's
fixed 20-point data set and any translation slip in the hand-typed
values or the x-spacing would silently change the runner's plotted
output.

A fixed, hand-written 20-point data set: x linearly spaced over
[min_x, max_x], y a hand-typed noisy roughly-linear series
(4.5+1.0, 4.2+1.0, 5.2+2.0, ..., 5.0+10.0).

Assumed module path:
``src/chapters/ch9/factory/train_data_linear_fitter_factory.py``,
function ``get_train_data(min_x, max_x)``.
"""
import pytest

from src.chapters.ch9.factory.train_data_linear_fitter_factory import get_train_data

EXPECTED_OUTPUTS = [
    4.5 + 1.0, 4.2 + 1.0, 5.2 + 2.0, 5.4 + 2.0, 5.0 + 3.0,
    5.6 + 3.0, 5.0 + 4.0, 5.2 + 4.0, 5.3 + 5.0, 5.6 + 5.0,
    5.0 + 6.0, 5.2 + 6.0, 5.0 + 7.0, 5.1 + 7.0, 4.7 + 8.0,
    4.9 + 8.0, 4.9 + 9.0, 4.7 + 9.0, 5.2 + 10.0, 5.0 + 10.0,
]


def test_get_train_data_has_twenty_samples():
    data = get_train_data(0.0, 5.0)
    assert data.n_samples() == 20


def test_get_train_data_outputs_match_the_hand_typed_series():
    data = get_train_data(0.0, 5.0)
    assert data.outputs == pytest.approx(EXPECTED_OUTPUTS)


def test_get_train_data_inputs_are_linearly_spaced_over_the_requested_range():
    min_x, max_x = 0.0, 5.0
    data = get_train_data(min_x, max_x)
    xs = [data.input_as_list(i)[0] for i in range(data.n_samples())]
    assert xs[0] == pytest.approx(min_x)
    assert xs[-1] == pytest.approx(max_x)
    assert xs == sorted(xs)


def test_get_train_data_respects_a_different_x_range():
    data = get_train_data(-1.0, 1.0)
    xs = [data.input_as_list(i)[0] for i in range(data.n_samples())]
    assert xs[0] == pytest.approx(-1.0)
    assert xs[-1] == pytest.approx(1.0)
