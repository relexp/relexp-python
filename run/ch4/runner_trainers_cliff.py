"""Trains Q-Learning and Sarsa on the Cliff Walk scenario and plots both.

Java reference: run.ch4.RunnerTrainersCliff
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch4\\RunnerTrainersCliff.java)

Book-scale: ``CliffRunnerFactory.produceDependencies()`` (Sutton-style
agent params -- optimistic init + TD clipping -- and
``TrainerParametersFactoryCliff.produceManyEpisodes()`` = 5000 episodes).
Per ch4-test-notes.md, ``main`` accepts an overridable ``n_episodes``
(default 5000, matching Java's hard-coded value) so this runner is
testable at small scale, and returns ``(dependencies, trainers, axes)``.

python -m run.ch4.runner_trainers_cliff
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch4.implem.cliff_walk.factory.cliff_runner_factory import (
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
    axes += show_and_save_plots(dependencies.qlearning, trainers.qlearning.recorder,
                                 "_QlearningCliff", NOF_DIGITS)
    axes += show_and_save_plots(dependencies.sarsa, trainers.sarsa.recorder,
                                 "_sarsaCliff", NOF_DIGITS)

    if show:
        plt.show()

    return dependencies, trainers, axes


if __name__ == "__main__":
    main()
