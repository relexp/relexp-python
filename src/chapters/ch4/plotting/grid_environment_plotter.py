"""Static-layout heat map of a grid environment (walls/terminal/fail cells).

Java reference: chapters.ch4.plotting.GridEnvironmentPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\plotting\\GridEnvironmentPlotter.java)

For each cell, classifies as wall ("X") / terminal-non-fail ("T") / fail
("F") / other ("."), rendered as a text-annotated heat map -- same shape
as chapter 3's ``StateValueMemoryPlotter`` (text-in-cell heat map, reused
pattern). Java's ``cellTypeMap`` has no entry for a state that is both
wall AND terminal/fail (never happens in this chapter's scenarios), so
only these four outcomes are exercised.

Translated as chapter-local Matplotlib (not the shared XChart
``GridPlotHelper``/``HeatMapChart`` infrastructure -- no Python
equivalent exists, nor is one warranted per ch3's precedent of not
pre-building a core plotting layer ahead of demonstrated cross-chapter
reuse, see ch4-analysis.md section 8).
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from src.core.gridrl.environment_grid import EnvironmentGridI
from src.core.gridrl.state_grid import StateGrid

_CELL_TYPE_MAP = {
    (True, False, False): "X",
    (False, True, False): "T",
    (False, True, True): "F",
}
_CODE_OF_LABEL = {"X": 0.0, "T": 1.0, "F": 2.0, ".": 3.0}


class GridEnvironmentPlotter:
    def __init__(self, environment: EnvironmentGridI) -> None:
        self.environment = environment

    @staticmethod
    def of(environment: EnvironmentGridI) -> "GridEnvironmentPlotter":
        return GridEnvironmentPlotter(environment)

    def get_string_grid(self) -> list[list[str]]:
        informer = self.environment.informer()
        n_cols = informer.get_pos_x_min_max()[1] + 1
        n_rows = informer.get_pos_y_min_max()[1] + 1
        grid: list[list[str]] = []
        for y in range(n_rows):
            row = []
            for x in range(n_cols):
                state = StateGrid.of(x, y)
                cell_type = (informer.is_wall(state), informer.is_terminal(state), informer.is_fail(state))
                row.append(_CELL_TYPE_MAP.get(cell_type, "."))
            grid.append(row)
        return grid

    def plot(self, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
        if ax is None:
            _, ax = plt.subplots()

        grid = self.get_string_grid()
        n_rows = len(grid)
        n_cols = len(grid[0])

        data = np.array([[_CODE_OF_LABEL[grid[y][x]] for x in range(n_cols)] for y in range(n_rows)])

        ax.imshow(data, origin="lower", cmap="tab10", vmin=0, vmax=len(_CODE_OF_LABEL) - 1)
        for y in range(n_rows):
            for x in range(n_cols):
                ax.text(x, y, grid[y][x], ha="center", va="center")

        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        return ax
