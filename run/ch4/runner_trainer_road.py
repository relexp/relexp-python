"""Trains four Q-Learning variants on the Blocked Road Lane scenario and plots all.

Java reference: run.ch4.RunnerTrainerRoad
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch4\\RunnerTrainerRoad.java)

Book-scale: ``RoadRunnerFactory.produceDependencies()`` (high-learning-
rate, low-learning-rate, high-learning-rate+discount-0.9, and a
stochastic-fail-reward variant -- 5000 episodes each, via
``TrainerGridParameters.new_default()``). See
``road_runner_factory.py``'s module docstring for a documented Java
quirk this translation preserves exactly: the "low learning" variant's
actual training-time learning-rate/prob-random schedule is inherited,
unrecomputed, from the high-learning base dependencies.

python -m run.ch4.runner_trainer_road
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
