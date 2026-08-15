"""Sweeps the cannon's firing angle from 0 to 90 degrees and plots the
resulting ballistic distance vs. angle -- no agent/training involved, just
``EnvironmentCannon.step`` applied directly, illustrating why the optimal
angle (~32 degrees, see ``TrainerCannon``'s convergence target) is well
short of the no-wind ballistic optimum of 45 degrees.

DEVIATION FROM JAVA: ``RunnerCannonDistancePlotter`` saves its chart under
chapter 11's picture folder (``ConfigFactory.pathPicsConfig().ch11()``)
even though it only uses chapter 10 code -- a confirmed Java bug. This
Python runner does not reproduce that mix-up (it returns an ``Axes``
instead of saving to any path).

Run via: python -m run.ch10.runner_cannon_distance_plotter
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt

from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default


def main(n_points: int = 100, show: bool = True) -> plt.Axes:
    environment = EnvironmentCannon.of(create_default())
    angles_in_degrees = [90.0 * i / (n_points - 1) for i in range(n_points)]
    distances = [environment.step(math.radians(a)).distance for a in angles_in_degrees]

    _, ax = plt.subplots()
    ax.plot(angles_in_degrees, distances)
    ax.set_xlabel("Angle (Degrees)")
    ax.set_ylabel("Distance (m)")

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
