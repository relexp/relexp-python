"""The fitted long-memory heat map: x-axis "deltaX" (paddle-ball
horizontal distance at predicted ball-hits-floor time), y-axis "timeHit
(s)" (predicted time until the ball reaches the floor), color = the
memory's value estimate at that reduced state.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch14.factory.factory_plot_data import get_grid_data, get_x_data, get_y_data
from src.chapters.ch14.implem.pong.pong_settings import PongSettings

TITLE = "Memory values"
X_LABEL = "deltaX"
Y_LABEL = "timeHit (s)"


def plot_memory_heat_map(memory, settings: PongSettings, length: int = 100) -> matplotlib.axes.Axes:
    x_data = get_x_data(length, settings)
    y_data = get_y_data(length, settings)
    grid = get_grid_data(memory, length, settings)

    _, ax = plt.subplots()
    mesh = ax.pcolormesh(x_data, y_data, grid, shading="auto")
    plt.colorbar(mesh, ax=ax)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(TITLE)
    return ax
