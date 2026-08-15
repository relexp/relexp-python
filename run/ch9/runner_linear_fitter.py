"""Fits a straight line to ``TrainDataLinearFitterFactory``'s 20-point
noisy data set by batch gradient descent and plots (a) the data scatter
plus fitted line and (b) the per-epoch full-data-set mean absolute error
curve.

Unlike Java's ``RunnerLinearFitter`` (which saves its charts under the
chapter-11 picture path -- a documented Java bug, see
ch9-conversion-notes.md), this runner does not reproduce that path
mix-up; it returns Axes for the caller to save/show as chapter 9 output.

Run via: python -m run.ch9.runner_linear_fitter
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch9.factory.train_data_linear_fitter_factory import get_train_data
from src.chapters.ch9.gradient_descent.linear_fitter import LinearFitter
from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor

N_ITEMS_LINE = 100


def _phi_extractor() -> PhiExtractor:
    extractor = PhiExtractor.empty()
    extractor.add_function(lambda x: 1)
    extractor.add_function(lambda x: x[0])
    return extractor


def main(n_epochs: int = 100, batch_size: int = 1, min_x: float = 0.0, max_x: float = 5.0,
         learning_rate: float = 0.1, show: bool = True):
    data = get_train_data(min_x, max_x)
    fitter = LinearFitter.of(data, _phi_extractor(), learning_rate)
    errors = fitter.fit_and_return_error_per_epoch(n_epochs, batch_size)

    x_line = [min_x + i * (max_x - min_x) / (N_ITEMS_LINE - 1) for i in range(N_ITEMS_LINE)]
    y_line = fitter.calc_outputs([[x] for x in x_line])

    scatter_ax = _plot_scatter_and_line(data, x_line, y_line)
    error_ax = _plot_error_curve(errors)

    if show:
        plt.show()

    return fitter, data, errors, [scatter_ax, error_ax]


def _plot_scatter_and_line(data, x_line: list[float], y_line: list[float]) -> plt.Axes:
    _, ax = plt.subplots()
    ax.plot(x_line, y_line, color="black")
    xs = [row[0] for row in data.inputs_as_list_list()]
    ax.scatter(xs, data.outputs, color="gray")
    return ax


def _plot_error_curve(errors: list[float]) -> plt.Axes:
    _, ax = plt.subplots()
    ax.plot(range(1, len(errors) + 1), errors, color="black")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    return ax


if __name__ == "__main__":
    main()
