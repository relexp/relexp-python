"""Fits a bucketed/tabular memory to a sampled sigmoid function and plots
the resulting (staircase-like) approximation.

Java reference: run.ch2.RunnerSigmoidFunctionFitter
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch2\\RunnerSigmoidFunctionFitter.java)

Random sampling is unseeded (mirrors Java's unseeded ``Math.random()``), so
exact fitted values are not reproducible run-to-run -- only the
shape/convergence behavior is meaningful, per ch2-analysis.md section 10.

python -m run.ch2.runner_sigmoid_function_fitter
"""
from __future__ import annotations

import random

import matplotlib.pyplot as plt

from src.chapters.ch2.factory.fitter_function_factory import produce_output
from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.plotting.sigmoid_fitting_plotter import plot_xy_line
from src.core.gadget.training.train_data import TrainData
from src.core.util.math_util import sigmoid

N_EPOCHS = 1000
N_POINTS = 1000
N_SAMPLES = 1000
FILE_NAME = "sigmoid_fitted"


def main(
    n_epochs: int = N_EPOCHS,
    n_points: int = N_POINTS,
    n_samples: int = N_SAMPLES,
    show: bool = True,
):
    parameters = produce_default()
    data = _get_train_data(parameters.range, n_samples)
    fitter = produce_output(parameters)
    for _ in range(n_epochs):
        fitter.fit(data)

    x_list = parameters.get_x_list(n_points)
    y_list = fitter.read_list(x_list)
    ax = plot_xy_line(x_list, y_list)

    if show:
        plt.show()

    return ax


def _get_train_data(range_: float, n_samples: int) -> TrainData:
    data = TrainData.empty()
    for _ in range(n_samples):
        x_rand = random.uniform(-range_, range_)
        y = sigmoid(x_rand)
        data.add_list_in([x_rand], y)
    return data


if __name__ == "__main__":
    main()
