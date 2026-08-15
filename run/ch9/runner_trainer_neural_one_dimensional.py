"""Trains ``SimpleNeuralNet`` (chapter 9's hand-rolled replacement for
Java's Deeplearning4j network) on y=x data, recording the LOSS/PRED1/
PRED10 trajectory each iteration, then plots the fitted correlation curve
and the three moving-average error-band training curves.

``SimpleNeuralNet`` trains full-batch by design, so each "iteration" here
is one full-batch Adam step over the entire data set (Java's DataSet
iterator instead sub-batches within each outer iteration, but every
outer iteration is still a full epoch either way). ``use_working_init``
is a Python-only addition (Java hard-codes ``buildWillWork()`` and only
documents ``buildWillFail()`` as a manual swap) that lets a caller
exercise the dead-ReLU failure demo without editing code.

Run via: python -m run.ch9.runner_trainer_neural_one_dimensional
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch9.factory.data_generator_neural_factory import generate_data
from src.chapters.ch9.factory.neural_net_builder import build_will_fail, build_will_work
from src.chapters.ch9.plotting.error_band_plotter_neural_one_dim_regression import (
    plot_error_band_neural_one_dim_regression,
)
from src.chapters.ch9.plotting.measures_one_dim_regression_neural import (
    MeasuresOneDimRegressionNeural,
)
from src.chapters.ch9.plotting.measures_one_dim_regression_neural_enum import (
    MeasuresOneDimRegressionNeuralEnum,
)
from src.chapters.ch9.plotting.neural_one_dim_regression_recorder import (
    NeuralOneDimRegressionRecorder,
)

MIN_X = 0.0
MAX_X = 10.0
N_ITEMS_PLOTTING = 100
EVAL_LEFT = 1.0
EVAL_RIGHT = 10.0


def main(n_iter: int = 100, n_samples: int = 100, use_working_init: bool = True, show: bool = True):
    net = build_will_work() if use_working_init else build_will_fail()
    xs, ys = generate_data(n_samples, MIN_X, MAX_X)

    recorder = NeuralOneDimRegressionRecorder.empty()
    for _ in range(n_iter):
        net.train_step(xs, ys)
        recorder.add(MeasuresOneDimRegressionNeural(
            error=net.loss(xs, ys),
            value_left=net.forward(EVAL_LEFT),
            value_right=net.forward(EVAL_RIGHT),
        ))

    in_plotting = [MIN_X + i * (MAX_X - MIN_X) / (N_ITEMS_PLOTTING - 1) for i in range(N_ITEMS_PLOTTING)]
    correlation_ax = _plot_correlation(in_plotting, net)
    loss_ax = plot_error_band_neural_one_dim_regression(recorder, MeasuresOneDimRegressionNeuralEnum.LOSS)
    pred1_ax = plot_error_band_neural_one_dim_regression(recorder, MeasuresOneDimRegressionNeuralEnum.PRED1)
    pred10_ax = plot_error_band_neural_one_dim_regression(recorder, MeasuresOneDimRegressionNeuralEnum.PRED10)

    if show:
        plt.show()

    return net, recorder, [correlation_ax, loss_ax, pred1_ax, pred10_ax]


def _plot_correlation(in_plotting: list[float], net) -> plt.Axes:
    _, ax = plt.subplots()
    ax.plot(in_plotting, in_plotting, color="black", label="Ref.")
    ax.plot(in_plotting, net.predict(in_plotting), color="gray", label="Neural prediction")
    ax.legend()
    return ax


if __name__ == "__main__":
    main()
