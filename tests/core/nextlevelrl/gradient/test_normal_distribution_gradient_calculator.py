"""Tests for the new
``core.nextlevelrl.gradient.NormalDistributionGradientCalculator``.

Java reference: core.nextlevelrl.gradient.NormalDistributionGradientCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\nextlevelrl\\gradient\\NormalDistributionGradientCalculator.java)

No direct Java test exists for this CORE class by itself -- its only
Java test is via chapter 10's wrapper
(``chapters.ch10.cannon.domain.trainer.GradLogCalculatorContinuousAction``,
``TestGradLogCalculatorContinuousAction.java``, translated at the
chapter level in
``tests/chapters/ch10/test_grad_log_calculator_continuous_action.py``
with the book's worked examples). This file adds direct, lower-level
coverage of the formula and its default-vs-explicit ``smallest_denom``
floor (ch10-analysis.md section 6), independent of any chapter-10 code:

    denom       = max(std**2, smallest_denom)
    grad_mean   = (action - mean) / denom
    grad_logstd = (action - mean)**2 / denom - 1

``smallest_denom`` defaults to ``SMALLEST_DENOM = 1e-2`` in Java when no
explicit value is supplied to the constructor (only the chapter's
``GradLogCalculatorContinuousAction.of(trainerParameters)`` overrides it,
with ``TrainerParametersCannon.denomMinGradLog``, e.g. 1e-5 for
``forTest()``/1e-3 for ``forRunning()``) -- both the default and the
explicit-override construction paths are tested here.

Assumed module path:
``src/core/nextlevelrl/gradient/normal_distribution_gradient_calculator.py``,
class ``NormalDistributionGradientCalculator`` with a class-level
``SMALLEST_DENOM = 1e-2`` default, a static ``of(smallest_denom)``
factory, a no-arg constructor defaulting to ``SMALLEST_DENOM``, and a
``gradient(action, mean, std) -> tuple[float, float]`` method returning
``(grad_mean, grad_log_std)`` (a plain tuple -- no ``Pair``-equivalent
needed, per ch10-analysis.md section 4).
"""
import pytest

from src.core.nextlevelrl.gradient.normal_distribution_gradient_calculator import (
    NormalDistributionGradientCalculator,
)


def test_gradient_at_action_equal_to_mean_gives_zero_mean_gradient():
    calc = NormalDistributionGradientCalculator.of(1e-5)
    grad_mean, _grad_log_std = calc.gradient(2.0, 2.0, 2.72)
    assert grad_mean == pytest.approx(0.0, abs=1e-9)


def test_gradient_matches_book_worked_example_10_9():
    """(a=4, m=2, s=2.72) -> (gradzm=0.27, gradzs=-0.46) -- book's own
    worked example, ch10-analysis.md section 6."""
    calc = NormalDistributionGradientCalculator.of(1e-5)
    grad_mean, grad_log_std = calc.gradient(4.0, 2.0, 2.72)
    assert grad_mean == pytest.approx(0.27, abs=1e-3)
    assert grad_log_std == pytest.approx(-0.46, abs=1e-3)


def test_gradient_matches_closed_form_directly():
    action, mean, std, smallest_denom = 3.5, 1.0, 0.8, 1e-5
    calc = NormalDistributionGradientCalculator.of(smallest_denom)
    grad_mean, grad_log_std = calc.gradient(action, mean, std)
    denom = max(std ** 2, smallest_denom)
    assert grad_mean == pytest.approx((action - mean) / denom, rel=1e-9)
    assert grad_log_std == pytest.approx((action - mean) ** 2 / denom - 1.0, rel=1e-9)


def test_default_smallest_denom_floors_a_tiny_std():
    """With no explicit smallest_denom, the class must default to
    SMALLEST_DENOM = 1e-2 (Java's constant), not 0 -- otherwise a very
    small std would blow the gradient up toward infinity instead of
    being floored."""
    calc = NormalDistributionGradientCalculator()
    action, mean, std = 1.0, 0.0, 1e-6  # std**2 = 1e-12, far below 1e-2
    grad_mean, _ = calc.gradient(action, mean, std)
    expected = (action - mean) / 1e-2  # denom floored at SMALLEST_DENOM
    assert grad_mean == pytest.approx(expected, rel=1e-6)


def test_explicit_smallest_denom_overrides_the_default():
    calc = NormalDistributionGradientCalculator.of(1e-8)
    action, mean, std = 1.0, 0.0, 1e-6
    grad_mean, _ = calc.gradient(action, mean, std)
    denom = max(std ** 2, 1e-8)  # std**2 = 1e-12 < 1e-8, still floored, but at the smaller value
    expected = (action - mean) / denom
    assert grad_mean == pytest.approx(expected, rel=1e-6)


def test_gradient_when_std_dominates_denom_no_flooring_applied():
    calc = NormalDistributionGradientCalculator.of(1e-5)
    action, mean, std = 5.0, 1.0, 2.0  # std**2 = 4.0 >> 1e-5
    grad_mean, grad_log_std = calc.gradient(action, mean, std)
    denom = std ** 2
    assert grad_mean == pytest.approx((action - mean) / denom, rel=1e-9)
    assert grad_log_std == pytest.approx((action - mean) ** 2 / denom - 1.0, rel=1e-9)
