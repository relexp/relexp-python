"""Trains n-step Sarsa with first-visit AFTER-episode updates on the
splitting-path grid; prints the learned memory and plots state values,
greedy policy, and RETURN/TD_ERROR/N_STEPS training progress.

Run via: python -m run.ch6.runner_trainer_state_action_control_after_episode_splitting
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt

from src.chapters.ch6.domain.trainers.after_episode import TrainerStateActionControlAfterEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    learn_policy_splitting_after_epis,
)
from src.chapters.ch6.plotting.grid_agent_plotter_multi_step import plot_training_summary

N_EPISODES = 1000
LEARNING_RATE_START = 0.1
BACKUP_HORIZON = 3
NOF_DIGITS = 2


def main(n_episodes: int = N_EPISODES, backup_horizon: int = BACKUP_HORIZON,
         learning_rate_start: float = LEARNING_RATE_START, show: bool = True):
    dependencies = learn_policy_splitting_after_epis(backup_horizon, n_episodes, learning_rate_start)
    trainer = TrainerStateActionControlAfterEpisode.of(dependencies)
    trainer.train()
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"memory = {dependencies.agent.get_memory()}")

    axes = plot_training_summary(dependencies, trainer.recorder, NOF_DIGITS)
    if show:
        plt.show()
    return dependencies, trainer, axes


if __name__ == "__main__":
    main()
