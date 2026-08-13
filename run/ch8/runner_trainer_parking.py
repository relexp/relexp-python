"""Trains a differential-Sarsa parking agent and plots its
training-evolution curves, action/value heat maps, and accept-advantage
curve. Unlike Java's hard-coded 100,000-step run, ``max_steps`` is
overridable here so a smoke test can exercise a small workload instead of
the book-scale run.

Run via: python -m run.ch8.runner_trainer_parking
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt

from src.chapters.ch8.domain.environment.start_state_supplier import zero_occup_random_fee
from src.chapters.ch8.domain.trainer.trainer_dependencies_parking import TrainerDependenciesParking
from src.chapters.ch8.domain.trainer.trainer_parking import TrainerParking
from src.chapters.ch8.factory import (
    agent_parking_parameters_factory,
    parking_parameters_factory,
    trainer_dep_factory,
    trainer_parameters_factory,
)
from src.chapters.ch8.plotting import error_band_plotter_parking
from src.chapters.ch8.plotting.agent_parking_memory_curve_plotter import plot_accept_advantage
from src.chapters.ch8.plotting.agent_parking_memory_heat_map_plotter import plot_memory

FEE_CHARGING = 2.0  # 2 or 3, per the book's discussion


def main(max_steps: int = 100_000, fee_charging: float = FEE_CHARGING,
         show: bool = True) -> tuple[TrainerDependenciesParking, TrainerParking, list[plt.Axes]]:
    env_par = dataclasses.replace(
        parking_parameters_factory.for_running(), fee_charging=fee_charging, max_steps=max_steps)
    agent_par = agent_parking_parameters_factory.for_running()
    tp = trainer_parameters_factory.for_running()
    start_sup = zero_occup_random_fee(env_par)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)

    trainer = TrainerParking.of(dependencies)
    trainer.train()

    axes: list[plt.Axes] = []
    axes += error_band_plotter_parking.plot_train_evolution(trainer)
    axes.append(plot_memory(dependencies, is_actions=True))
    axes.append(plot_memory(dependencies, is_actions=False))
    axes.append(plot_accept_advantage(dependencies))

    if show:
        plt.show()

    return dependencies, trainer, axes


if __name__ == "__main__":
    main()
