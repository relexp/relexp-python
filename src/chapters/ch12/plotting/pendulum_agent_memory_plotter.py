"""Two diagnostic heat maps over the ``(theta, angular speed)`` state
space: the trained policy's chosen torque, and the learned value function.

Grid: 50x50 over ``(theta in pendulum_parameters.theta_space(50), spd in
pendulum_parameters.narrow_spd_space(50))`` -- note ``narrow_spd_space`` is
a QUARTER-width window around 0, not the full speed range, so these heat
maps zoom in on the near-equilibrium speed region. Axis labels are the
REVERSE of the data array's ``[theta_idx][spd_idx]`` indexing: x-axis =
angular speed, y-axis = theta (same convention as chapter 11's lunar heat
maps).
"""
from __future__ import annotations

import math
from typing import Callable

import matplotlib.axes
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum

N_COL_ROWS_HEAT_MAP = 50
X_AXIS_LABEL = "Angular speed (deg/s)"
Y_AXIS_LABEL = "Theta (deg)"
TORQUE_TITLE = "Torque (Nm)"
VALUE_TITLE = "Value"


def compute_grid_data(
        func: Callable[[StatePendulum], float], pp: PendulumParameters, n: int = N_COL_ROWS_HEAT_MAP,
) -> tuple[list[float], list[float], list[list[float]]]:
    theta_list = pp.theta_space(n)
    spd_list = pp.narrow_spd_space(n)
    data = [[func(StatePendulum.of_start(theta, spd)) for spd in spd_list] for theta in theta_list]
    return theta_list, spd_list, data


def plot_heat_maps(
        dependencies, n: int = N_COL_ROWS_HEAT_MAP,
) -> tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]:
    agent = dependencies.agent
    pp = dependencies.environment.parameters

    theta_list, spd_list, torque_data = compute_grid_data(
        lambda s: agent.choose_action_no_exploration(s).torque, pp, n)
    _, _, value_data = compute_grid_data(
        lambda s: max(av.action_value for av in agent.read(s)) * 100, pp, n)

    theta_deg = [math.degrees(t) for t in theta_list]
    spd_deg = [math.degrees(s) for s in spd_list]

    torque_ax = _plot_one(theta_deg, spd_deg, torque_data, TORQUE_TITLE, show_legend=True)
    value_ax = _plot_one(theta_deg, spd_deg, value_data, VALUE_TITLE, show_legend=False)
    return torque_ax, value_ax


def _plot_one(
        theta_deg: list[float], spd_deg: list[float], data: list[list[float]], title: str, show_legend: bool,
) -> matplotlib.axes.Axes:
    _, ax = plt.subplots()
    mesh = ax.pcolormesh(spd_deg, theta_deg, data, shading="auto")
    if show_legend:
        distinct_values = sorted({round(v, 6) for row in data for v in row})
        handles = [Patch(color=mesh.cmap(mesh.norm(v)), label=f"{v:g}") for v in distinct_values]
        ax.legend(handles=handles, loc="upper right")
    else:
        plt.colorbar(mesh, ax=ax)
    ax.set_xlabel(X_AXIS_LABEL)
    ax.set_ylabel(Y_AXIS_LABEL)
    ax.set_title(title)
    return ax
