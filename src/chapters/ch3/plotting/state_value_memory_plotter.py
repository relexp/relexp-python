"""Text-annotated heat map of a fitted ``StateValueMemoryGrid``.

Java reference: chapters.ch3.plotting.StateValueMemoryPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\plotting\\StateValueMemoryPlotter.java)

Java builds an XChart ``HeatMapChart`` via the shared
``StringTextChartFactory``/``ChartSaver`` infrastructure, none of which
exists in Python (see ch3-conversion-notes.md's core-converter section:
deliberately not translated as a shared ``src/core`` plotting layer).
Translated here as a small, chapter-local Matplotlib function using
``imshow`` for the cell coloring plus one ``ax.text`` annotation per
cell, following the ch2 plotting precedent (functions/classes returning
``Axes``, no shared "chart creator" abstraction).

Data: an ``nRows x nCols`` grid of *strings* (row index = y, column index
= x, matching Java's ``valueData[y][x]``) -- ``"."`` for wall or terminal
cells, otherwise the fitted state value rounded to 2 decimal digits. This
is a TEXT-annotated heat map, not a bare numeric colormap: every
non-wall/non-terminal cell shows its rounded ``V(s)`` as text, letting the
reader visually trace the path from the split point toward the two
differently-valued goal branches.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid

NOF_DIGITS = 2


class StateValueMemoryPlotter:
    def __init__(
        self, memory: StateValueMemoryGrid, parameters: EnvironmentParametersSplitting
    ) -> None:
        self.memory = memory
        self.parameters = parameters
        self._informer = InformerSplitting.create(parameters)

    def get_string_grid(self) -> list[list[str]]:
        n_cols = self.parameters.pos_x_min_max[1] + 1
        n_rows = self.parameters.pos_y_min_max[1] + 1
        return [[self._cell_text(x, y) for x in range(n_cols)] for y in range(n_rows)]

    def _cell_text(self, x: int, y: int) -> str:
        state = StateGrid.of(x, y)
        is_wall = state in self.parameters.wall_states
        is_terminal = self._informer.is_terminal(state)
        if is_wall or is_terminal:
            return "."
        return f"{self.memory.read(state):.{NOF_DIGITS}f}"

    def plot(self, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
        if ax is None:
            _, ax = plt.subplots()

        grid = self.get_string_grid()
        n_rows = len(grid)
        n_cols = len(grid[0])

        data = np.full((n_rows, n_cols), np.nan)
        for y in range(n_rows):
            for x in range(n_cols):
                try:
                    data[y, x] = float(grid[y][x])
                except ValueError:
                    pass  # "." cells (wall/terminal) stay NaN -- uncolored

        ax.imshow(data, origin="lower", cmap="viridis")
        for y in range(n_rows):
            for x in range(n_cols):
                ax.text(x, y, grid[y][x], ha="center", va="center")

        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        return ax
