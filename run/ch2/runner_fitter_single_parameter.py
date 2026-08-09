"""Fits a single scalar memory cell toward a fixed target for several
learning rates, and plots the convergence curves.

Java reference: run.ch2.RunnerFitterSingleParameter
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch2\\RunnerFitterSingleParameter.java)

python -m run.ch2.runner_fitter_single_parameter
"""
from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt

from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.factory.training_results_generator import get_training_results
from src.chapters.ch2.plotting.single_parameter_fitting_plotter import (
    plot_single_parameter_fitting,
)

LEARNING_RATES = [0.1, 0.2, 0.4, 0.8]
NOF_ITERATIONS = 51
FILE_NAME = "fitterSingleParameter"


def main(
    learning_rates: list[float] = LEARNING_RATES,
    nof_iterations: int = NOF_ITERATIONS,
    show: bool = True,
):
    params = replace(produce_default(), nof_iterations=nof_iterations)
    training_results = get_training_results(params, learning_rates)
    ax = plot_single_parameter_fitting(training_results, learning_rates)

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
