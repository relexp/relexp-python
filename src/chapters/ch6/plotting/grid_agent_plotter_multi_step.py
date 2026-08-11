"""Policy / state-value heat maps for a trained ch6 multi-step grid agent.

Same grid/heat-map rendering pattern as chapter 4's ``GridAgentPlotter``,
adapted to read through ``AgentGridMultiStepI.read(state)`` instead of
ch4's ``read_value(state)`` (``choose_action_no_exploration`` is named
identically on both agent interfaces).
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch4.plotting.progress_measures_plotter import plot_progress_measure
from src.chapters.ch6.domain.trainer_dep.trainer_dependencies_multi_step import (
    TrainerDependenciesMultiStep,
)
from src.core.gridrl.environment_grid import EnvironmentGridI
from src.core.gridrl.state_grid import StateGrid
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class GridAgentPlotterMultiStep:
    def __init__(self, environment: EnvironmentGridI, agent, nof_digits: int) -> None:
        self.environment = environment
        self.agent = agent
        self.nof_digits = nof_digits

    @staticmethod
    def of(dependencies: TrainerDependenciesMultiStep, nof_digits: int) -> "GridAgentPlotterMultiStep":
        return GridAgentPlotterMultiStep(dependencies.environment, dependencies.agent, nof_digits)

    def get_policy_string_grid(self) -> list[list[str]]:
        return self._get_string_grid(show_value=False)

    def get_value_string_grid(self) -> list[list[str]]:
        return self._get_string_grid(show_value=True)

    def _get_string_grid(self, show_value: bool) -> list[list[str]]:
        n_cols, n_rows = self._n_cols(), self._n_rows()
        informer = self.environment.informer()
        grid: list[list[str]] = []
        for y in range(n_rows):
            row = []
            for x in range(n_cols):
                state = StateGrid.of(x, y)
                if informer.is_terminal(state) or informer.is_wall(state):
                    row.append(".")
                elif show_value:
                    row.append(f"{self.agent.read(state):.{self.nof_digits}f}")
                else:
                    row.append(str(self.agent.choose_action_no_exploration(state)))
            grid.append(row)
        return grid

    def plot_policy(self, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
        return self._plot_string_grid(self.get_policy_string_grid(), ax)

    def plot_values(self, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
        return self._plot_string_grid(self.get_value_string_grid(), ax)

    def _n_cols(self) -> int:
        return self.environment.informer().get_pos_x_min_max()[1] + 1

    def _n_rows(self) -> int:
        return self.environment.informer().get_pos_y_min_max()[1] + 1

    @staticmethod
    def _plot_string_grid(grid: list[list[str]], ax: matplotlib.axes.Axes | None) -> matplotlib.axes.Axes:
        if ax is None:
            _, ax = plt.subplots()

        n_rows = len(grid)
        n_cols = len(grid[0])
        for y in range(n_rows):
            for x in range(n_cols):
                ax.text(x, y, grid[y][x], ha="center", va="center")

        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(-0.5, n_rows - 0.5)
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        return ax


def plot_training_summary(dependencies: TrainerDependenciesMultiStep, recorder: RecorderProgressMeasures,
                           nof_digits: int = 2) -> list[matplotlib.axes.Axes]:
    """The 5-axes plot triplet-plus-pair shared by all four control-trainer
    runners: state-value heat map, greedy-policy heat map, then RETURN /
    TD_ERROR / N_STEPS progress-measure line charts."""
    plotter = GridAgentPlotterMultiStep.of(dependencies, nof_digits)
    return [
        plotter.plot_values(),
        plotter.plot_policy(),
        plot_progress_measure(recorder, ProgressMeasureEnum.RETURN),
        plot_progress_measure(recorder, ProgressMeasureEnum.TD_ERROR),
        plot_progress_measure(recorder, ProgressMeasureEnum.N_STEPS),
    ]
