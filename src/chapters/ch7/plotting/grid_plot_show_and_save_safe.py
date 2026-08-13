"""Chapter-7 equivalent of ch4's ``grid_plot_show_and_save.show_and_save_plots``:
policy + value heat maps, windowed RETURN/N_STEPS curves, plus a
little-filtering SIZE_MEMORY curve showing the safety layer's growth.
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch4.plotting.grid_agent_plotter import GridAgentPlotter
from src.chapters.ch4.plotting.progress_measures_plotter import plot_progress_measure
from src.chapters.ch7.plotting.progress_measure_plotter_raw import plot_progress_measure_no_filtering
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures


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

    ax_n_steps = plot_progress_measure(recorder, ProgressMeasureEnum.N_STEPS)
    ax_n_steps.set_title(f"{file_name}_{ProgressMeasureEnum.N_STEPS}")

    ax_size_memory = plot_progress_measure_no_filtering(recorder, ProgressMeasureEnum.SIZE_MEMORY)
    ax_size_memory.set_title(f"{file_name}_{ProgressMeasureEnum.SIZE_MEMORY}")

    return [ax_policy, ax_values, ax_return, ax_n_steps, ax_size_memory]
