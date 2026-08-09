"""Standalone visualization of the logarithmic learning-rate decay
schedule's shape, independent of any environment.

Java reference: run.ch3.RunnerLogarithmicDecay
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch3\\RunnerLogarithmicDecay.java)

Java hard-codes ``OUT_END = 0.01``, ``ITERATION_END = 10_001``, and
``START_LIST = [90d, 50d, 10d]`` as static fields. Per ch3-test-notes.md
("Runner coverage"), ``main`` accepts these as overridable keyword
parameters (defaulting to the same book-scale values) plus a ``show``
flag, and returns the chart ``Axes``.

python -m run.ch3.runner_logarithmic_decay
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch3.plotting.logarithmic_decay_plotter import plot_logarithmic_decay

OUT_END = 0.01
ITERATION_END = 10_001
START_LIST = [90.0, 50.0, 10.0]


def main(
    starts: list[float] | None = None,
    out_end: float = OUT_END,
    iteration_end: int = ITERATION_END,
    show: bool = True,
) -> plt.Axes:
    if starts is None:
        starts = START_LIST

    ax = plot_logarithmic_decay(starts, out_end, iteration_end)

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
