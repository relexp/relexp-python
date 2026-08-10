"""Trains two exploration variants on the Treasure Hunt scenario and plots both.

Java reference: run.ch4.RunnerTrainerTreasure
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch4\\RunnerTrainerTreasure.java)

Book-scale: ``TreasureRunnerFactory.produceDependencies()`` (both variants
share the same base agent params; only the trainer's ``prob_random``
schedule differs -- "low"/"high" exploration -- 100,000 episodes each).

python -m run.ch4.runner_trainer_treasure
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch4.implem.treasure.factory.treasure_runner_factory import (
    Dependencies,
    N_EPISODES,
    Trainers,
    produce_dependencies,
    produce_trainers,
)
from src.chapters.ch4.plotting.grid_plot_show_and_save import show_and_save_plots

NOF_DIGITS = 0


def main(n_episodes: int = N_EPISODES, show: bool = True) -> tuple[Dependencies, Trainers, list[plt.Axes]]:
    dependencies = produce_dependencies(n_episodes=n_episodes)
    trainers = produce_trainers(dependencies)
    trainers.train()

    axes: list[plt.Axes] = []
    axes += show_and_save_plots(dependencies.low_exploration, trainers.low_exploration.recorder,
                                 "_treasureLowExpl", NOF_DIGITS)
    axes += show_and_save_plots(dependencies.high_exploration, trainers.high_exploration.recorder,
                                 "_treasureHighExpl", NOF_DIGITS)

    if show:
        plt.show()

    return dependencies, trainers, axes


if __name__ == "__main__":
    main()
