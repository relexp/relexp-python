"""Tests for chapters.ch10.bandit.domain.trainer.GradLogCalculatorDiscreteActions.

Java reference:
chapters.ch10.bandit.domain.trainer.GradLogCalculatorDiscreteActions
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\trainer\\GradLogCalculatorDiscreteActions.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestGradLogCalculator.java.

grad_log(z_i) = onehot(indexAction)[i] - probArray[i]  (softmax
policy-gradient log-derivative for a discrete action).

This is the chapter's clearest, most portable regression fixture
(ch10-analysis.md section 7) -- ported with the exact same worked-example
values, including the book's own worked example 10.3.

Assumed module path:
``src/chapters/ch10/bandit/domain/trainer/grad_log_calculator_discrete_actions.py``,
function ``calc(index_action: int, prob_array: list[float]) -> list[float]``.
"""
import pytest

from src.chapters.ch10.bandit.domain.trainer.grad_log_calculator_discrete_actions import calc

TOL = 1e-6


def test_0d5_0d5_action_0():
    index_action = 0
    prob_array = [0.5, 0.5]
    expected = [0.5, -0.5]
    result = calc(index_action, prob_array)
    assert result == pytest.approx(expected, abs=TOL)


def test_0d5_0d5_action_1():
    index_action = 1
    prob_array = [0.5, 0.5]
    expected = [-0.5, 0.5]
    result = calc(index_action, prob_array)
    assert result == pytest.approx(expected, abs=TOL)


def test_as_worked_example_10d3():
    index_action = 0
    prob_array = [0.7311, 0.2689]
    expected = [0.2689, -0.2689]
    result = calc(index_action, prob_array)
    assert result == pytest.approx(expected, abs=TOL)


def test_grad_log_sums_to_zero():
    """Additional: onehot - probArray always sums to zero when probArray
    itself sums to one (1 - sum(probArray) == 0), a useful sanity
    invariant of the softmax log-derivative for any number of actions."""
    result = calc(1, [0.2, 0.5, 0.3])
    assert sum(result) == pytest.approx(0.0, abs=TOL)


def test_grad_log_taken_action_component_is_one_minus_its_probability():
    result = calc(2, [0.1, 0.3, 0.6])
    assert result[2] == pytest.approx(1 - 0.6, abs=TOL)
    assert result[0] == pytest.approx(-0.1, abs=TOL)
    assert result[1] == pytest.approx(-0.3, abs=TOL)
