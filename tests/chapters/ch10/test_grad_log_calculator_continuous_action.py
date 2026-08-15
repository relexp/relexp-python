"""Tests for chapters.ch10.cannon.domain.trainer.GradLogCalculatorContinuousAction.

Java reference:
chapters.ch10.cannon.domain.trainer.GradLogCalculatorContinuousAction
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\trainer\\GradLogCalculatorContinuousAction.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestGradLogCalculatorContinuousAction.java.

Thin wrapper around core.nextlevelrl.gradient.NormalDistributionGradientCalculator
(see tests/core/nextlevelrl/gradient/test_normal_distribution_gradient_calculator.py
for the lower-level formula/denom-floor coverage), constructed from
TrainerParametersCannon.denomMinGradLog (forTest() -> 1e-5).

The Java test is @ParameterizedTest/@CsvSource; translated to
pytest.mark.parametrize with the exact same 5 rows, including the book's
own worked example 10.9 (a=4,m=2,s=2.72 -> gradzm=0.27,gradzs=-0.46).

Assumed module path:
``src/chapters/ch10/cannon/domain/trainer/grad_log_calculator_continuous_action.py``
-- class ``GradLogCalculatorContinuousAction`` with
``.of(trainer_parameters)`` and
``.grad_log(action, mean_and_std) -> GradientMeanAndLogStd``.
"""
import pytest

from src.chapters.ch10.cannon.domain.trainer.grad_log_calculator_continuous_action import (
    GradLogCalculatorContinuousAction,
)
from src.chapters.ch10.factory.factory_trainer_parameters_cannon import for_test
from src.core.gadget.math.mean_and_std import MeanAndStd


@pytest.fixture
def calculator():
    trainer_parameters = for_test()
    return GradLogCalculatorContinuousAction.of(trainer_parameters)


@pytest.mark.parametrize(
    "a,m,s,gradzm,gradzs",
    [
        (0, 0, 1, 0, -1),
        (1, 0, 1, 1, 0),
        (4, 2, 2.72, 0.27, -0.46),  # worked example 10.9
        (2, 2, 2.72, 0, -1.0),
        (0, 2, 2.72, -0.27, -0.46),
    ],
)
def test_grad_log_matches_java_worked_examples(calculator, a, m, s, gradzm, gradzs):
    grad_log = calculator.grad_log(a, MeanAndStd.of(m, s))
    assert grad_log.mean == pytest.approx(gradzm, abs=1e-3)
    assert grad_log.std == pytest.approx(gradzs, abs=1e-3)


def test_denom_min_grad_log_is_wired_from_trainer_parameters():
    """RL correctness: the wrapper must actually use
    TrainerParametersCannon.denomMinGradLog as the calculator's
    smallest_denom -- not silently fall back to the core class's own
    default (1e-2). With a tiny std, a small denomMinGradLog (1e-5) and a
    large one (1e-1) must give visibly different gradients."""
    from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon

    small_denom_params = TrainerParametersCannon(
        denom_min_grad_log=1e-5, n_episodes=10, learning_rate_start=0.1, learning_rate_end=0.1)
    large_denom_params = TrainerParametersCannon(
        denom_min_grad_log=1e-1, n_episodes=10, learning_rate_start=0.1, learning_rate_end=0.1)

    calc_small = GradLogCalculatorContinuousAction.of(small_denom_params)
    calc_large = GradLogCalculatorContinuousAction.of(large_denom_params)

    action, mean, std = 1.0, 0.0, 1e-4  # std**2 = 1e-8, below both floors
    grad_small = calc_small.grad_log(action, MeanAndStd.of(mean, std))
    grad_large = calc_large.grad_log(action, MeanAndStd.of(mean, std))
    assert grad_small.mean != pytest.approx(grad_large.mean, rel=1e-3)
    assert abs(grad_small.mean) > abs(grad_large.mean)  # smaller floor -> larger gradient
