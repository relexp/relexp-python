"""Tests for ``domain.policy_evaluator.evaluator_settings.EvaluatorSettings``.

Java reference: chapters.ch5.domain.policy_evaluator.EvaluatorSettings
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\domain\\policy_evaluator\\EvaluatorSettings.java)

No Java test exists for this class; added per this agent's spec
("parameter handling"). Java:

    of(learningRate, gamma, nIterations) = ofRandomActionAlso(learningRate, gamma, nIterations, 0.0)
    ofRandomActionAlso(learningRate, gamma, nIterations, probRandomAction)
    getDecayingLearningRate() = LogarithmicDecay.of(learningRate.first, learningRate.second, nIterations)

``of`` (used by walk and splitting, both purely-deterministic-policy
evaluations) defaults ``probRandomAction`` to 0.0; ``ofRandomActionAlso``
(used by dice, with ``probRandomAction=1.0``) sets it explicitly -- this
distinction matters because ``PolicyDice`` reads
``settings.probRandomAction()`` to decide its explore/exploit branch (see
test_policy_dice.py).

Expected Python shape: ``EvaluatorSettings(learning_rate_start_end:
tuple[float, float], gamma: float, n_iterations: int, prob_random_action:
float = 0.0)`` with factory functions ``of(learning_rate_start_end,
gamma, n_iterations)`` / ``of_random_action_also(learning_rate_start_end,
gamma, n_iterations, prob_random_action)`` and a
``get_decaying_learning_rate() -> LogarithmicDecay`` method.
"""
import pytest

from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import (
    EvaluatorSettings,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


def test_of_defaults_prob_random_action_to_zero():
    settings = EvaluatorSettings.of((0.1, 0.01), gamma=1.0, n_iterations=100)
    assert settings.prob_random_action == pytest.approx(0.0)


def test_of_random_action_also_sets_the_explicit_probability():
    settings = EvaluatorSettings.of_random_action_also(
        (0.1, 0.01), gamma=1.0, n_iterations=100, prob_random_action=1.0
    )
    assert settings.prob_random_action == pytest.approx(1.0)


def test_of_stores_gamma_and_n_iterations():
    settings = EvaluatorSettings.of((0.1, 0.01), gamma=0.9, n_iterations=50)
    assert settings.gamma == pytest.approx(0.9)
    assert settings.n_iterations == 50


def test_get_decaying_learning_rate_matches_a_directly_built_logarithmic_decay():
    settings = EvaluatorSettings.of((10.0, 0.1), gamma=1.0, n_iterations=100)
    decay = settings.get_decaying_learning_rate()
    expected = LogarithmicDecay.of(10.0, 0.1, 100)
    for t in (0, 25, 50, 100):
        assert decay.calc_out(t) == pytest.approx(expected.calc_out(t))


def test_get_decaying_learning_rate_with_equal_start_and_end_is_constant():
    """Mirrors walk's and splitting's actual factory configuration (flat
    learning rate, start == end)."""
    settings = EvaluatorSettings.of((0.001, 0.001), gamma=1.0, n_iterations=10_000)
    decay = settings.get_decaying_learning_rate()
    for t in (0, 1, 5000, 9999, 10000):
        assert decay.calc_out(t) == pytest.approx(0.001)
