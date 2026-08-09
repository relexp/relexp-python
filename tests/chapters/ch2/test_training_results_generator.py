"""Tests for TrainingResultsGenerator.

Java reference: chapters.ch2.factory.TrainingResultsGenerator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\factory\\TrainingResultsGenerator.java)

For each learning rate: builds a fresh FitterSingleParameter, trains it
against a single fixed sample (input=[0], target=OUTPUT_TARGET=1.0) for
``nof_iterations`` iterations, recording ``fitter.read(0)`` after each
iteration, then PREPENDS START_W=0.0 to the front of that series. So the
series for each learning rate has length ``nof_iterations + 1``: the
initial value first, then one value per iteration (ch2-analysis.md
section 6). This length must match what the plotter/chart expects
(``ManyLinesChartCreatorFactory`` uses ``nItems = nofIterations + 1``).

Because each learning rate starts a fresh FitterSingleParameter with
w_0=START_W=0.0 and target=OUTPUT_TARGET=1.0, the whole series has a
closed form: w_n = OUTPUT_TARGET * (1 - (1 - lr) ** n). This directly
catches wrong learning-rate placement, wrong update ordering, or reusing
a single fitter across learning rates instead of a fresh one per rate.
"""
from dataclasses import replace

import pytest

from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.factory.training_results_generator import (
    OUTPUT_TARGET,
    START_W,
    get_training_results,
)

LEARNING_RATES = [0.1, 0.2, 0.4, 0.8]


def _params(nof_iterations):
    return replace(produce_default(), nof_iterations=nof_iterations)


def test_series_length_is_nof_iterations_plus_one():
    n = 5
    results = get_training_results(_params(n), LEARNING_RATES)
    for lr in LEARNING_RATES:
        assert len(results.get_outputs(lr)) == n + 1


def test_series_starts_at_start_w():
    results = get_training_results(_params(5), LEARNING_RATES)
    for lr in LEARNING_RATES:
        assert results.get_outputs(lr)[0] == pytest.approx(START_W)


def test_series_matches_delta_rule_closed_form():
    n = 5
    results = get_training_results(_params(n), LEARNING_RATES)
    for lr in LEARNING_RATES:
        series = results.get_outputs(lr)
        for i in range(1, n + 1):
            expected = OUTPUT_TARGET * (1 - (1 - lr) ** i)
            assert series[i] == pytest.approx(expected, abs=1e-9)


def test_each_learning_rate_starts_from_a_fresh_fitter():
    """If the same underlying fitter/memory were mistakenly reused across
    learning rates (instead of building a fresh FitterSingleParameter per
    rate, as TrainingResultsGenerator does), every series after the first
    would start above START_W. This test would catch that."""
    results = get_training_results(_params(3), LEARNING_RATES)
    for lr in LEARNING_RATES:
        assert results.get_outputs(lr)[0] == pytest.approx(0.0)


def test_higher_learning_rate_converges_faster():
    """Educational point of this chapter (ch2-analysis.md section 1):
    higher learning rate -> faster convergence toward the target, for
    every iteration index."""
    n = 5
    results = get_training_results(_params(n), LEARNING_RATES)
    for i in range(1, n + 1):
        errors = [abs(OUTPUT_TARGET - results.get_outputs(lr)[i]) for lr in LEARNING_RATES]
        assert errors == sorted(errors, reverse=True)
