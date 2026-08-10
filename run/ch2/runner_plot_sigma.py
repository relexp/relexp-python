"""Reference plot of the raw (unfitted) sigmoid function.

A baseline to visually compare against the tabular/fitted approximation
produced by ``runner_sigmoid_function_fitter``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.plotting.sigmoid_fitting_plotter import plot_xy_line
from src.core.util.math_util import sigmoid

N_POINTS = 1000
FILE_NAME = "sigmoid"


def main(n_points: int = N_POINTS, show: bool = True):
    parameters = produce_default()
    x_list = parameters.get_x_list(n_points)
    y_list = [sigmoid(x) for x in x_list]
    ax = plot_xy_line(x_list, y_list)

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
