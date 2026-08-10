"""Smoothed fitting-error-vs-iteration line charts: a single MC error
curve (dice runner) or MC vs. TD side-by-side (the splitting-path
comparison runner) -- both smoothed with ``MovingAverage``.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.core.gadget.math.moving_average import MovingAverage


def plot_error_vs_iteration(
    error_list: list[float], window_length: int, ax: matplotlib.axes.Axes | None = None
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    smoothed = MovingAverage(window_length, error_list).get_filtered()
    ax.plot(range(len(smoothed)), smoothed)
    ax.set_xlabel("Fit")
    ax.set_ylabel("Error")
    return ax


def plot_mc_vs_td_error(
    error_list_mc: list[float],
    error_list_td: list[float],
    window_length: int,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    smoothed_mc = MovingAverage(window_length, error_list_mc).get_filtered()
    smoothed_td = MovingAverage(window_length, error_list_td).get_filtered()
    ax.plot(range(len(smoothed_mc)), smoothed_mc, label="Monte carlo")
    ax.plot(range(len(smoothed_td)), smoothed_td, label="Policy evaluation")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error")
    ax.legend()
    return ax
