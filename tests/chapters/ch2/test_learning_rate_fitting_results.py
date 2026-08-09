"""Tests for LearningRateFittingResults.

Java reference: chapters.ch2.domain.parameter_fitting.LearningRateFittingResults
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\parameter_fitting\\LearningRateFittingResults.java)

Thin wrapper around a ``dict[float, list[float]]`` mapping a learning
rate to its fitted-value series. Kept as a small dedicated type (rather
than a bare dict) because it carries meaning (``add``/``get_outputs``)
and is used directly by the plotter -- see ch2-analysis.md section 9.
"""
from src.chapters.ch2.domain.parameter_fitting.learning_rate_fitting_results import (
    LearningRateFittingResults,
)


def test_empty_has_no_entries():
    results = LearningRateFittingResults.empty()
    assert results.get_outputs(0.1) is None


def test_add_and_get_outputs_roundtrip():
    results = LearningRateFittingResults.empty()
    results.add(0.1, [0.0, 0.1, 0.19])
    assert results.get_outputs(0.1) == [0.0, 0.1, 0.19]


def test_multiple_learning_rates_are_independent():
    results = LearningRateFittingResults.empty()
    results.add(0.1, [0.0, 0.1])
    results.add(0.8, [0.0, 0.8])
    assert results.get_outputs(0.1) == [0.0, 0.1]
    assert results.get_outputs(0.8) == [0.0, 0.8]


def test_get_outputs_for_missing_learning_rate_returns_none():
    """Mirrors Java's Map.get returning null for an absent key, rather
    than raising."""
    results = LearningRateFittingResults.empty()
    results.add(0.1, [0.0, 0.1])
    assert results.get_outputs(0.9) is None
