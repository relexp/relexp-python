"""Tests for ``factory.splitting_dependencies_factory``.

Java reference: chapters.ch5.factory.SplittingDependenciesFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\factory\\SplittingDependenciesFactory.java)

No Java test exists. Java: ``optimalPolicy(settings)`` and
``createSplittingRandomPolicy(settings)`` both wire
``EnvironmentSplittingMc`` + ``StartStateSupplierMostLeftSplitting`` +
``StateMemorySplitting``, differing only in which policy
(``PolicyMcSplittingOptimal`` vs ``PolicyMcSplittingRandom``) drives
episode generation. Only ``optimalPolicy`` is actually used by the one
runner that references this factory (``RunnerPlotErrorVersusIterationForSplittingPath``),
and even then with its start-state supplier overridden (ch5-analysis.md
section 3) -- so ``createSplittingRandomPolicy`` is present but unused
by any runner; still tested here directly since it's part of the public
factory surface.

TRANSLATION NAMING NOTE (judgment call, see ch5-test-notes.md): named
``produce_optimal_policy(settings)`` / ``produce_random_policy(settings)``
here rather than Java's ``optimalPolicy``/``createSplittingRandomPolicy``,
for consistency with this codebase's ``produce...`` factory-function
naming convention (see test_dice_dependencies_factory.py's identical
note).
"""
import pytest

from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import (
    EvaluatorSettings,
)
from src.chapters.ch5.factory.splitting_dependencies_factory import (
    produce_optimal_policy,
    produce_random_policy,
)
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


def _settings(n_iterations=20):
    return EvaluatorSettings.of((0.001, 0.001), gamma=1.0, n_iterations=n_iterations)


def test_optimal_policy_dependencies_start_at_the_most_left_state():
    dependencies = produce_optimal_policy(_settings())
    assert dependencies.start_state_supplier.get_start_state() == StateSplittingMc.of(0, 1)


def test_random_policy_dependencies_start_at_the_most_left_state():
    dependencies = produce_random_policy(_settings())
    assert dependencies.start_state_supplier.get_start_state() == StateSplittingMc.of(0, 1)


def test_optimal_policy_dependencies_use_the_supplied_settings():
    settings = _settings(n_iterations=42)
    dependencies = produce_optimal_policy(settings)
    assert dependencies.settings.n_iterations == 42


def test_optimal_and_random_dependencies_each_get_their_own_fresh_memory():
    dep_optimal = produce_optimal_policy(_settings())
    dep_random = produce_random_policy(_settings())
    dep_optimal.state_memory.write(StateSplittingMc.of(2, 1), 5.0)
    assert dep_random.state_memory.read(StateSplittingMc.of(2, 1)) == pytest.approx(0.0)
