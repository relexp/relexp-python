"""Line chart visualizing the shape of the logarithmic decay schedule.

One line per starting value in ``starts``, with y computed via
``LogarithmicDecay.of(start, out_end, iteration_end).calc_out(t)``.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


def plot_logarithmic_decay(
    starts: list[float],
    out_end: float,
    iteration_end: int,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    x_list = list(range(iteration_end))
    for start in starts:
        decay = LogarithmicDecay.of(start, out_end, iteration_end)
        y_list = [decay.calc_out(t) for t in x_list]
        ax.plot(x_list, y_list, label=str(float(start)))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Learning rate (%)")
    ax.legend()
    return ax
