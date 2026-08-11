"""Trains n-step Sarsa with first-visit AFTER-episode updates on the
Treasure grid; plots state values, greedy policy, and training progress.

The book-scale Java runner trains 50,000 episodes; smoke-test callers
should pass a far smaller ``n_episodes``.

Run via: python -m run.ch6.runner_trainer_state_action_control_after_episode_treasure
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch6.domain.trainers.after_episode import TrainerStateActionControlAfterEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_treasure import treasure
from src.chapters.ch6.plotting.grid_agent_plotter_multi_step import plot_training_summary

N_EPISODES = 50_000
LEARNING_RATE_START = 0.1
BACKUP_HORIZON = 10
NOF_DIGITS = 0


def main(n_episodes: int = N_EPISODES, backup_horizon: int = BACKUP_HORIZON,
         learning_rate_start: float = LEARNING_RATE_START, show: bool = True):
    dependencies = treasure(backup_horizon, n_episodes, learning_rate_start)
    trainer = TrainerStateActionControlAfterEpisode.of(dependencies)
    trainer.train()

    axes = plot_training_summary(dependencies, trainer.recorder, NOF_DIGITS)
    if show:
        plt.show()
    return dependencies, trainer, axes


if __name__ == "__main__":
    main()
