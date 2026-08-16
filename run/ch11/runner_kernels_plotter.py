"""Diagnostic scatter of the critic's (and, since they share the same
grid-construction code, also the actor's) RBF kernel-center positions --
independent of training, so the dependency bundle is built with dummy
step_horizon/n_episodes values that are never exercised.

Run via: python -m run.ch11.runner_kernels_plotter
"""
from __future__ import annotations

from typing import Optional

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch11.domain.environment.radial_basis_adapter import as_spd, as_y_pos
from src.chapters.ch11.factory.dependency_factory import produce
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default

X_LABEL = "Speed (m/s)"
Y_LABEL = "Position (m)"

DUMMY_VALUE = 0


def main(show: bool = True, ax: Optional[matplotlib.axes.Axes] = None) -> matplotlib.axes.Axes:
    ep = produce_default()
    dependencies = produce(ep, DUMMY_VALUE, DUMMY_VALUE)
    memory = dependencies.agent.critic_memory.memory

    x_positions = [as_spd(memory.kernels.get(i)) for i in range(memory.n_kernels())]
    y_positions = [as_y_pos(memory.kernels.get(i)) for i in range(memory.n_kernels())]

    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(x_positions, y_positions)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
