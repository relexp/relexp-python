"""Single-row text-annotated heat map of the learned per-position state
values for chapter 5's random walk.

Renders the same visual meaning as Java's ``HeatMapWithTextFactoryWalk``
(one real row of data, x=1..5) without reproducing its
``x + (y-1)*100`` cell-indexing trick, which exists purely to pad the
Java chart with two blank framing rows -- plotting-API ceremony, not
meaningful data.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch5.implem.walk.random_walk_parameters import RandomWalkParameters
from src.chapters.ch5.implem.walk.state_walk import StateWalk

NOF_DIGITS = 2


def get_value_row(memory, parameters: RandomWalkParameters) -> list[str]:
    row = []
    for x in range(parameters.x_min, parameters.x_max + 1):
        state = StateWalk.of(x)
        row.append(f"{memory.read(state):.{NOF_DIGITS}f}" if memory.is_present(state) else ".")
    return row


def plot_walk_values(
    memory, parameters: RandomWalkParameters, ax: matplotlib.axes.Axes | None = None
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    row = get_value_row(memory, parameters)
    for i, text in enumerate(row):
        ax.text(i, 0, text, ha="center", va="center")

    ax.set_xlim(-0.5, len(row) - 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks(range(len(row)))
    ax.set_xticklabels(range(parameters.x_min, parameters.x_max + 1))
    ax.set_yticks([])
    ax.set_xlabel("x")
    return ax
