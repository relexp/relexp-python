"""Per-episode/trial stair-step progress charts. x-axis is the plain
episode/trial INDEX (0, 1, 2, ...), never wall-clock time or environment
step count. Rendered with matplotlib's native ``where="post"`` stepping,
which achieves the same visual stair-step as Java's manual
``StairDataGenerator.generateWithEndStep`` point duplication without
needing to reproduce that duplication.
"""
from __future__ import annotations

from typing import List

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum
from src.chapters.ch14.plotting.recorder import Recorder

X_LABEL = "Trial"


def plot_measures(recorder: Recorder, measures: List[MeasuresCombLPEnum]) -> List[matplotlib.axes.Axes]:
    return [_plot_one(recorder, measure) for measure in measures]


def _plot_one(recorder: Recorder, measure: MeasuresCombLPEnum) -> matplotlib.axes.Axes:
    y_data = recorder.trajectory(measure)
    x_data = list(range(len(y_data)))
    _, ax = plt.subplots()
    ax.step(x_data, y_data, where="post", color="black")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(measure.description)
    return ax
