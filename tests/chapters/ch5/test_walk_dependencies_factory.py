"""Tests for ``factory.walk_dependencies_factory.produce()``.

Java reference: chapters.ch5.factory.WalkDependenciesFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\factory\\WalkDependenciesFactory.java)

No Java test exists (``TestPolicyEvaluationWalk`` exercises this factory
indirectly through the full evaluation -- see test_policy_evaluation_walk.py
-- but nothing pins the produced dependencies' *configuration* directly).
Java: ``LEARNING_RATE = 0.001`` (flat -- start==end, so the "decay" is
degenerate/constant), ``gamma=1``, ``nIterations=10_000``.
"""
import pytest

from src.chapters.ch5.factory.walk_dependencies_factory import produce


def test_settings_gamma_is_one():
    dependencies = produce()
    assert dependencies.settings.gamma == pytest.approx(1.0)


def test_settings_n_iterations_is_10000():
    dependencies = produce()
    assert dependencies.settings.n_iterations == 10_000


def test_learning_rate_is_flat_at_0_001():
    dependencies = produce()
    for t in (0, 1, 5000, 9999):
        assert dependencies.learning_rate.calc_out(t) == pytest.approx(0.001)


def test_produce_returns_a_fresh_empty_state_memory_and_error_list_each_call():
    dependencies = produce()
    assert dependencies.state_memory.is_empty()
    assert dependencies.error_list == []
