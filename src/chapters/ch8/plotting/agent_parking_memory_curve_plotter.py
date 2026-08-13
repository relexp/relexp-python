"""Accept-advantage curve: ``Q(ACCEPT) - Q(REJECT)`` per occupancy
(``0..n_spots-1``), one line per fee level, read directly from the
trained agent's memory (bypassing the policy/exploration layer). A
positive value means accepting is preferred at that occupancy/fee.

DEVIATION from Java: Java disables its legend and distinguishes the two
series only by line color; this Python port adds a legend since
matplotlib defaults differ from XChart and an unlabeled two-color line
chart is materially less readable without book-page context.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking

_COLORS = {FeeEnum.NotCharging: "black", FeeEnum.Charging: "gray"}


def plot_accept_advantage(dependencies, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    parameters = dependencies.environment.parameters
    memory = dependencies.agent.memory
    n_spots = parameters.n_spots
    x_data = list(range(n_spots))

    for fee in FeeEnum.all_fees():
        y_data = []
        for n_occup in x_data:
            s = StateParking.of_start(n_occup, fee)
            sa_acc = StateActionParking.of(s, ActionParking.ACCEPT)
            sa_rej = StateActionParking.of(s, ActionParking.REJECT)
            y_data.append(memory.read(sa_acc) - memory.read(sa_rej))
        ax.plot(x_data, y_data, label=fee.name, color=_COLORS.get(fee))

    ax.set_xlabel("Nof. occupied")
    ax.set_ylabel("Accept advantage")
    ax.legend()
    return ax
