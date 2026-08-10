"""Tests for ``factory.dice_dependencies_factory.produce()``.

Java reference: chapters.ch5.factory.DiceDependenciesFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\factory\\DiceDependenciesFactory.java)

No Java test exists. Java: ``LR_START=0.1, LR_END=0.01, GAMMA=1.0,
N_ITERATIONS=10_000, PROB_RANDOM_ACTION=1.0``.

TRANSLATION NAMING NOTE (judgment call, see ch5-test-notes.md): Java's
factory method is named ``dice()``; this test targets ``produce()``
instead, for consistency with every OTHER factory in this codebase
(ch3's and ch4's factories all expose a module-level ``produce(...)``
function rather than a Java-style verb named after the scenario -- see
tests/chapters/ch3/test_evaluator_dependencies_factory.py and
tests/chapters/ch4/*factory* usage). chapter-converter should follow
this codebase-wide convention rather than the literal Java method name.

DOCUMENTED QUIRK, preserved not "fixed" (ch5-analysis.md section 6):
``PROB_RANDOM_ACTION=1.0`` makes ``PolicyDice``'s greedy branch
effectively unreachable (see test_policy_dice.py for the mechanism-level
test) -- ``RunnerPolicyEvaluationDice`` evaluates a fully random T/S
policy in practice. This factory test pins that this IS the shipped
configuration, not a bug to quietly lower.
"""
import pytest

from src.chapters.ch5.factory.dice_dependencies_factory import produce


def test_settings_learning_rate_bounds():
    dependencies = produce()
    assert dependencies.settings.learning_rate_start_end == pytest.approx((0.1, 0.01))


def test_settings_gamma_is_one():
    dependencies = produce()
    assert dependencies.settings.gamma == pytest.approx(1.0)


def test_settings_n_iterations_is_10000():
    dependencies = produce()
    assert dependencies.settings.n_iterations == 10_000


def test_settings_prob_random_action_is_one():
    """Pins the documented quirk: the shipped dice policy is effectively
    fully random, not epsilon-greedy, because prob_random_action=1.0."""
    dependencies = produce()
    assert dependencies.settings.prob_random_action == pytest.approx(1.0)


def test_produce_returns_a_fresh_empty_state_action_memory_and_error_list_each_call():
    dependencies = produce()
    assert dependencies.state_action_memory.is_empty()
    assert dependencies.error_list == []
