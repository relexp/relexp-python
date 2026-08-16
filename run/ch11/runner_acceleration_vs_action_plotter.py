"""Pure physics sanity-check plot: acceleration vs. applied thrust force,
independent of any agent/training. Forces are swept in NEWTONS and
converted to kN before calling ``EnvironmentLunar.acceleration``.

Run via: python -m run.ch11.runner_acceleration_vs_action_plotter
"""
from __future__ import annotations

from typing import Optional

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar, force_in_kilo_newton
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default

START = -1000
END = 3000
STEP = 100

X_LABEL = "Force (N)"
Y_LABEL = "Acc. (m/s2)"


def main(
        start: int = START, end: int = END, step: int = STEP, show: bool = True,
        ax: Optional[matplotlib.axes.Axes] = None,
) -> matplotlib.axes.Axes:
    environment = EnvironmentLunar.of(produce_default())
    forces = _range_inclusive(start, end, step)
    accelerations = [environment.acceleration(force_in_kilo_newton(force)) for force in forces]

    if ax is None:
        _, ax = plt.subplots()
    ax.plot(forces, accelerations)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)

    if show:
        plt.show()

    return ax


def _range_inclusive(start: int, end: int, step: int) -> list[float]:
    n = (end - start) // step + 1
    return [float(start + i * step) for i in range(n)]


if __name__ == "__main__":
    main()
