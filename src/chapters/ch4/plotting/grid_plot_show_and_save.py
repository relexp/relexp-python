"""Common post-training plotting step shared by all three non-animated ch4 runners.

Java reference: chapters.ch4.plotting.GridPlotShowAndSave
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\plotting\\GridPlotShowAndSave.java)

    showAndSavePlots(dependencies, recorder, fileName, nofDigits, picPath, plotCfg):
        agentPlotter.saveAndPlotPolicy(fileName+"_policy")
        agentPlotter.saveAndPlotStateValues(fileName+"_values")
        progressPlotter.plotAndSave([RETURN, TD_ERROR])

Translated as a small function returning the produced ``Axes`` (policy
heat map, value heat map, RETURN curve, TD-error curve -- 4 per trained
variant) rather than saving PNGs to disk (no ``ChartSaver``/``PathAndFile``
equivalent exists or is warranted in Python; CLAUDE.md: translate what the
plot represents, not the Java plotting/saving API). Titles mirror Java's
file-name suffixes for the same "which variant is this" educational
value.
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
