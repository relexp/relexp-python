"""Three diagnostic heat maps over the whole ``(position, speed)`` state
space, showing what the trained policy/value function look like: the
actor's mean thrust force, the physics-transformed acceleration that
force produces, and the critic's learned state value.

All three share axes x=Speed (m/s), y=Position (m) over an
``n`` x ``n`` grid of ``(y_space, spd_space)`` -- note the returned grid's
array indexing is ``data[y_index][spd_index]`` (position first), the
reverse of the chart's x/y axis order.
"""
from __future__ import annotations

from typing import Callable

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies

N_COL_ROWS_HEAT_MAP = 50
X_AXIS_LABEL = "Speed (m/s)"
Y_AXIS_LABEL = "Position (m)"


def compute_grid_data(
        func: Callable[[StateLunar], float], ep: LunarParameters, n: int = N_COL_ROWS_HEAT_MAP,
) -> tuple[list[float], list[float], list[list[float]]]:
    y_list = ep.y_space(n)
    spd_list = ep.spd_space(n)
    data = [[func(StateLunar.of(y, spd)) for spd in spd_list] for y in y_list]
    return y_list, spd_list, data


def _plot_one(y_list: list[float], spd_list: list[float], data: list[list[float]], title: str) -> matplotlib.axes.Axes:
    _, ax = plt.subplots()
    mesh = ax.pcolormesh(spd_list, y_list, data, shading="auto")
    plt.colorbar(mesh, ax=ax)
    ax.set_xlabel(X_AXIS_LABEL)
    ax.set_ylabel(Y_AXIS_LABEL)
    ax.set_title(title)
    return ax


def plot_heat_maps(
        dependencies: TrainerDependencies, n: int = N_COL_ROWS_HEAT_MAP,
) -> tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]:
    agent = dependencies.agent
    env = dependencies.environment
    ep = env.parameters

    y_list, spd_list, force_data = compute_grid_data(lambda s: agent.read_actor(s).mean, ep, n)
    force_ax = _plot_one(y_list, spd_list, force_data, "Force")

    _, _, accel_data = compute_grid_data(lambda s: env.acceleration(agent.read_actor(s).mean), ep, n)
    accel_ax = _plot_one(y_list, spd_list, accel_data, "Acceleration")

    _, _, value_data = compute_grid_data(lambda s: agent.read_critic(s), ep, n)
    value_ax = _plot_one(y_list, spd_list, value_data, "Value")

    return force_ax, accel_ax, value_ax
