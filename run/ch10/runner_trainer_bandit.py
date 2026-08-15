"""Trains the softmax-policy bandit agent against an environment that pays
out mostly on LEFT, then plots the filtered SUMREWARDS trajectory and the
raw (unfiltered) PROBLEFT/GRADLOGLEFT trajectories.

Unlike Java's fixed ``IS_MANY_EPIS`` switch between two hard-coded
trainer-parameter presets, ``n_episodes``/``learning_rate`` are exposed
directly as keyword arguments (defaulting to Java's ``IS_MANY_EPIS =
false`` path: ``highLearningRateFewEpis()``, lr=0.9, 100 episodes).

Run via: python -m run.ch10.runner_trainer_bandit
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch10.bandit.domain.agent.agent_bandit import AgentBandit
from src.chapters.ch10.bandit.domain.environment.environment_bandit import EnvironmentBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_bandit import TrainerBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_dependencies_bandit import (
    TrainerDependenciesBandit,
)
from src.chapters.ch10.bandit.domain.trainer.trainer_parameters_bandit import TrainerParametersBandit
from src.chapters.ch10.factory.factory_agent_parameters_bandit import equal_probability
from src.chapters.ch10.factory.factory_environment_parameters_bandit import (
    very_high_left_probability,
)
from src.chapters.ch10.plotting.error_band_plotter_bandit import plot_error_band_bandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum


def main(n_episodes: int = 100, learning_rate: float = 0.9, n_windows_filtering: int = 10, show: bool = True):
    agent = AgentBandit.of(equal_probability())
    environment_left_better = EnvironmentBandit.of(very_high_left_probability())
    trainer_par = TrainerParametersBandit(n_episodes=n_episodes, learning_rate=learning_rate)
    dependencies = TrainerDependenciesBandit.of(agent, environment_left_better, trainer_par)
    trainer = TrainerBandit.of(dependencies)
    trainer.train()

    recorder = trainer.recorder
    sum_rewards_ax = plot_error_band_bandit(
        recorder, MeasuresBanditEnum.SUMREWARDS, n_windows=n_windows_filtering, filter=True)
    prob_left_ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.PROBLEFT, filter=False)
    grad_log_left_ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.GRADLOGLEFT, filter=False)

    if show:
        plt.show()

    return trainer, [sum_rewards_ax, prob_left_ax, grad_log_left_ax]


if __name__ == "__main__":
    main()
