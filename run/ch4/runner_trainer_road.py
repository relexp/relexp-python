"""Trains four Q-Learning variants on the Blocked Road Lane scenario and plots all.

Run via: python -m run.ch4.runner_trainer_road
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch4.implem.blocked_road_lane.factory.road_runner_factory import (
    Dependencies,
    N_EPISODES,
    Trainers,
    produce_dependencies,
    produce_trainers,
)
from src.chapters.ch4.plotting.grid_plot_show_and_save import show_and_save_plots

NOF_DIGITS = 2


def main(n_episodes: int = N_EPISODES, show: bool = True) -> tuple[Dependencies, Trainers, list[plt.Axes]]:
    dependencies = produce_dependencies(n_episodes=n_episodes)
    trainers = produce_trainers(dependencies)
    trainers.train()

    axes: list[plt.Axes] = []
    axes += show_and_save_plots(dependencies.ql_high_learning, trainers.ql_high_learning.recorder,
                                 "_QlRoadHighLearning", NOF_DIGITS)
    axes += show_and_save_plots(dependencies.ql_low_learning, trainers.ql_low_learning.recorder,
                                 "_QlRoadLowLearning", NOF_DIGITS)
    axes += show_and_save_plots(dependencies.ql_high_learning_disc_d9,
                                 trainers.ql_high_learning_disc_d9.recorder,
                                 "_QlRoadHighLearningDiscD9", NOF_DIGITS)
    axes += show_and_save_plots(dependencies.ql_stochastic_fail_reward,
                                 trainers.ql_stochastic_fail_reward.recorder,
                                 "_QlRoadHStochastic", NOF_DIGITS)

    if show:
        plt.show()

    return dependencies, trainers, axes


if __name__ == "__main__":
    main()
