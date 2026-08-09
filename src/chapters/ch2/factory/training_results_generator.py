"""Generates convergence series for each learning rate.

Java reference: chapters.ch2.factory.TrainingResultsGenerator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\factory\\TrainingResultsGenerator.java)

For each learning rate: builds a fresh FitterSingleParameter (params with
that learning rate substituted in), trains it against a single fixed sample
(input=[0], target=OUTPUT_TARGET=1.0) for ``nof_iterations`` iterations,
recording ``fitter.read(0)`` after each iteration, then prepends
``START_W`` to the front of the series. Each series therefore has length
``nof_iterations + 1``.
"""
from __future__ import annotations

from dataclasses import replace

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.parameter_fitting.learning_rate_fitting_results import (
    LearningRateFittingResults,
)
from src.chapters.ch2.impl.parameter_fitting.fitter_single_parameter import FitterSingleParameter
from src.core.gadget.training.train_data import TrainData

OUTPUT_TARGET = 1.0
START_W = 0.0


def get_training_results(
    par0: FittingParameters, learning_rates: list[float]
) -> LearningRateFittingResults:
    training_results = LearningRateFittingResults.empty()
    for learning_rate in learning_rates:
        par1 = replace(par0, learning_rate=learning_rate)
        fitter = FitterSingleParameter.of(par1)
        data = TrainData.empty()
        outputs0 = _get_outputs(data, par0, fitter)
        outputs = [START_W] + outputs0
        training_results.add(learning_rate, outputs)
    return training_results


def _get_outputs(
    data: TrainData, par0: FittingParameters, fitter: FitterSingleParameter
) -> list[float]:
    data.add_list_in([0.0], OUTPUT_TARGET)
    results: list[float] = []
    for _ in range(par0.nof_iterations):
        fitter.fit(data)
        results.append(fitter.read(0.0))
    return results
