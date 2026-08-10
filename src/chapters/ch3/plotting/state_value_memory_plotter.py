"""Text-annotated heat map of a fitted ``StateValueMemoryGrid``.

Every non-wall/non-terminal cell shows its rounded state value as text
(``"."`` for wall/terminal cells), letting the reader trace the path from
the split point toward the two differently-valued goal branches.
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
