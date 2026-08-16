"""The chapter's central "effect of step horizon" figure: average return
vs. step horizon N, with an error bar per point across repeated
independent training runs.

Error bar convention (a deliberate DESIGN CHOICE, not a literal Java
port): Java's XChart renders ``max - min`` as a symmetric error magnitude
in EACH direction (total bar height ``2*(max-min)``). This uses
``(max - min) / 2`` instead so Matplotlib's symmetric ``errorbar`` yields
a total bar height of ``max - min``.
"""
from __future__ import annotations

from typing import Optional

import matplotlib.axes
import matplotlib.pyplot as plt

X_LABEL = "N - Step horizon"
Y_LABEL = "Average return"


def plot_n_step_results(
        n_steps_list: list[int],
        results_by_n_steps: dict[int, list[float]],
        ax: Optional[matplotlib.axes.Axes] = None,
) -> matplotlib.axes.Axes:
    y_values = [_average(results_by_n_steps[n]) for n in n_steps_list]
    y_errors = [_half_range(results_by_n_steps[n]) for n in n_steps_list]

    if ax is None:
        _, ax = plt.subplots()
    ax.errorbar(n_steps_list, y_values, yerr=y_errors, fmt="s", color="gray", ecolor="gray")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    return ax


def _average(values: list[float]) -> float:
    return sum(values) / len(values)


def _half_range(values: list[float]) -> float:
    return (max(values) - min(values)) / 2.0
