"""Per-action text-annotated heat map of the learned dice state-action
values, projected over count in {0,1} x sum in 0..6.

Cells for (sum, count) combinations that can never occur
(``StateDice.is_valid()`` False) show "." rather than a value. Reads
directly from ``StateActionMemoryDice`` rather than projecting through an
intermediate ``StateMemoryDice`` (Java's ``ValueMemoryMcPlotter``
adapter step, which this codebase has no equivalent generic charting
class for) -- same observable plot meaning, one fewer indirection.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import StateActionMemoryDice
from src.chapters.ch5.implem.dice.state_dice import StateDice

NOF_DIGITS = 2


def get_value_grid(
    state_action_memory: StateActionMemoryDice,
    action: ActionDice,
    sum_range: tuple[int, int] = (0, 6),
    count_range: tuple[int, int] = (0, 1),
) -> list[list[str]]:
    grid = []
    for count in range(count_range[0], count_range[1] + 1):
        row = []
        for sum_ in range(sum_range[0], sum_range[1] + 1):
            state = StateDice.of(sum_, count)
            if state.is_valid():
                value = state_action_memory.read(state, action)
                row.append(f"{value:.{NOF_DIGITS}f}")
            else:
                row.append(".")
        grid.append(row)
    return grid


def plot_dice_values(
    state_action_memory: StateActionMemoryDice,
    action: ActionDice,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    grid = get_value_grid(state_action_memory, action)
    n_rows = len(grid)
    n_cols = len(grid[0])

    data = np.full((n_rows, n_cols), np.nan)
    for count in range(n_rows):
        for sum_ in range(n_cols):
            try:
                data[count, sum_] = float(grid[count][sum_])
            except ValueError:
                pass  # "." cells (invalid sum/count combos) stay NaN -- uncolored

    ax.imshow(data, origin="lower", cmap="viridis")
    for count in range(n_rows):
        for sum_ in range(n_cols):
            ax.text(sum_, count, grid[count][sum_], ha="center", va="center")

    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax
