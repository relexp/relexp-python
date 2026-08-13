"""Two heat maps of the trained agent's tabular memory: the greedy action
letter per cell (``is_actions=True``) or the rounded learned value per
cell (``is_actions=False``). Fee is the y-axis (2 rows); occupancy is the
x-axis, ``0..n_spots-1`` -- the fully-occupied cell is deliberately
EXCLUDED, unlike ``AgentMemoryFactory``'s inclusive ``0..n_spots``
fixture range (see ch8-analysis.md section 2).
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking

NOF_DIGITS = 1


def plot_memory(dependencies, is_actions: bool, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    parameters = dependencies.environment.parameters
    agent = dependencies.agent
    n_cols = parameters.n_spots
    fees = FeeEnum.all_fees()

    for fee_idx, fee in enumerate(fees):
        for n_occup in range(n_cols):
            s = StateParking.of_start(n_occup, fee)
            text = (agent.choose_action_no_exploration(s).letter if is_actions
                    else f"{agent.value(s):.{NOF_DIGITS}f}")
            ax.text(n_occup, fee_idx, text, ha="center", va="center")

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, len(fees) - 0.5)
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(len(fees)))
    ax.set_yticklabels([fee.name for fee in fees])
    ax.set_xlabel("Nof. occupied")
    ax.set_ylabel("Fee")
    return ax
