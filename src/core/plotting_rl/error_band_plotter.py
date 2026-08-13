"""Mean +/- std error band vs. an arbitrary swept x-axis value (e.g. a
hyperparameter), for plotting one series per sweep configuration onto a
shared axes.

Unlike ``progress_measures_plotter``'s windowed-mean-vs-episode bands, this
plots one point per supplied ``x_values`` entry rather than smoothing a
per-episode trajectory. ``ax`` is a REQUIRED argument (not created here) so
a caller can accumulate several bands -- one per series -- onto one shared
axes across a sweep loop.
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.axes


def plot_error_band(ax: matplotlib.axes.Axes, x_values: Sequence[float], means: Sequence[float],
                     stds: Sequence[float], label: Optional[str] = None) -> matplotlib.axes.Axes:
    means = list(means)
    stds = list(stds)
    x_values = list(x_values)

    (line,) = ax.plot(x_values, means, marker="o", label=label)
    lower = [m - s for m, s in zip(means, stds)]
    upper = [m + s for m, s in zip(means, stds)]
    ax.fill_between(x_values, lower, upper, alpha=0.3, color=line.get_color())
    return ax
