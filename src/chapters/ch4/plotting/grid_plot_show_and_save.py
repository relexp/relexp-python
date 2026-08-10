"""Common post-training plotting step shared by the ch4 runners.

Produces policy and state-value heat maps plus RETURN and TD-error
progress curves for a trained variant.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch4.plotting.grid_agent_plotter import GridAgentPlotter
from src.chapters.ch4.plotting.progress_measures_plotter import plot_progress_measure
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


def show_and_save_plots(dependencies: TrainerGridDependencies,
                         recorder: RecorderProgressMeasures,
                         file_name: str,
                         nof_digits: int) -> list[matplotlib.axes.Axes]:
    agent_plotter = GridAgentPlotter.of(dependencies, nof_digits)

    ax_policy = agent_plotter.plot_policy()
    ax_policy.set_title(f"{file_name}_policy")

    ax_values = agent_plotter.plot_values()
    ax_values.set_title(f"{file_name}_values")

    ax_return = plot_progress_measure(recorder, ProgressMeasureEnum.RETURN)
    ax_return.set_title(f"{file_name}_{ProgressMeasureEnum.RETURN}")

    ax_td_error = plot_progress_measure(recorder, ProgressMeasureEnum.TD_ERROR)
    ax_td_error.set_title(f"{file_name}_{ProgressMeasureEnum.TD_ERROR}")

    return [ax_policy, ax_values, ax_return, ax_td_error]
