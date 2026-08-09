from dataclasses import replace

from core.foundation.gadget.training.train_data import TrainData
from chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from chapters.ch2.domain.parameter_fitting.learning_rate_fitting_results import LearningRateFittingResults
from chapters.ch2.impl.parameter_fitting.fitter_single_parameter import FitterSingleParameter

OUTPUT_TARGET = 1.0
START_W = 0.0


def get_training_results(par0: FittingParameters, learning_rates: list[float]) -> LearningRateFittingResults:
    results = LearningRateFittingResults.empty()
    for learning_rate in learning_rates:
        par1 = replace(par0, learning_rate=learning_rate)
        fitter = FitterSingleParameter.of(par1)
        data = TrainData.empty()
        outputs = [START_W] + _get_outputs(data, par0, fitter)
        results.add(learning_rate, outputs)
    return results


def _get_outputs(data: TrainData, par0: FittingParameters, fitter: FitterSingleParameter) -> list[float]:
    data.add_list_in([0.0], OUTPUT_TARGET)
    outputs = []
    for _ in range(par0.nof_iterations):
        fitter.fit(data)
        outputs.append(fitter.read(0.0))
    return outputs
