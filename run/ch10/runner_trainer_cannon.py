"""Trains the Gaussian-policy cannon agent to hit a fixed target distance,
then plots the filtered RETURN_MINUS_BASE/BASE/ANGLE/DISTANCE/MEAN/STD
trajectories (each its own chart, MEAN/STD/ANGLE in degrees).

``n_episodes`` overrides ``forRunning()``'s 10,000-episode default while
keeping its learning-rate-decay schedule and gradient-denominator floor,
so a caller can run a small smoke workload without changing the training
dynamics' shape.

Run via: python -m run.ch10.runner_trainer_cannon
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch10.cannon.domain.agent.agent_cannon import AgentCannon
from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_cannon import TrainerCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_dependencies_cannon import (
    TrainerDependenciesCannon,
)
from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon
from src.chapters.ch10.factory.factory_agent_parameters_cannon import (
    for_running,
    for_running_no_mean_clipping,
)
from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default
from src.chapters.ch10.factory.factory_trainer_parameters_cannon import for_running as trainer_for_running
from src.chapters.ch10.plotting.error_band_plotter_cannon import plot_error_band_cannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum


def main(n_episodes: int = 10_000, clip: bool = True, n_windows_filtering: int = 10, show: bool = True):
    trainer = _build_trainer(n_episodes, clip)
    trainer.train()

    recorder = trainer.recorder
    axes = [
        plot_error_band_cannon(recorder, measure, n_windows=n_windows_filtering, filter=True)
        for measure in (
            MeasuresCannonEnum.RETURN_MINUS_BASE,
            MeasuresCannonEnum.BASE,
            MeasuresCannonEnum.ANGLE,
            MeasuresCannonEnum.DISTANCE,
            MeasuresCannonEnum.MEAN,
            MeasuresCannonEnum.STD,
        )
    ]

    if show:
        plt.show()

    return trainer, axes


def _build_trainer(n_episodes: int, clip: bool) -> TrainerCannon:
    par_env = create_default()
    environment = EnvironmentCannon.of(par_env)
    par_agent = for_running() if clip else for_running_no_mean_clipping()
    agent = AgentCannon.of(par_agent)
    base_trainer_par = trainer_for_running()
    par_trainer = TrainerParametersCannon(
        denom_min_grad_log=base_trainer_par.denom_min_grad_log,
        n_episodes=n_episodes,
        learning_rate_start=base_trainer_par.learning_rate_start,
        learning_rate_end=base_trainer_par.learning_rate_end,
    )
    dependencies = TrainerDependenciesCannon.of(environment, agent, par_trainer)
    return TrainerCannon.of(dependencies)


if __name__ == "__main__":
    main()
