"""Training-progress line charts (RETURN, STD_ACTOR, TD_BEST_ACTION,
GRADIENT_ACTOR_MEAN vs. episode index) plus the three agent heat maps,
via the shared moving-average error-band plotter.
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.trainer_lunar_multi_step import TrainerLunarMultiStep
from src.chapters.ch11.plotting.heat_maps_agent_plotter import plot_heat_maps
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures

X_LABEL = "Episode"

PROGRESS_MEASURES = (
    ProgressMeasureEnum.RETURN,
    ProgressMeasureEnum.STD_ACTOR,
    ProgressMeasureEnum.TD_BEST_ACTION,
    ProgressMeasureEnum.GRADIENT_ACTOR_MEAN,
)


def plot_progress_measures(
        recorder: RecorderProgressMeasures, n_windows: int = 10,
) -> list[matplotlib.axes.Axes]:
    return [
        plot_error_band_moving_average(
            recorder.trajectory(measure), str(measure), x_label=X_LABEL, n_windows=n_windows)
        for measure in PROGRESS_MEASURES
    ]


def plot(
        trainer: TrainerLunarMultiStep, dependencies: TrainerDependencies, n_windows: int = 10,
) -> tuple[list[matplotlib.axes.Axes], tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]]:
    progress_axes = plot_progress_measures(trainer.recorder, n_windows=n_windows)
    heat_axes = plot_heat_maps(dependencies)
    return progress_axes, heat_axes
