"""Standalone visualization of the logarithmic learning-rate decay
schedule's shape, independent of any environment.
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
