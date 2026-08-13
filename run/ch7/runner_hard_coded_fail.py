"""Trains the hard-coded-fail Treasure variant (a fixed 9-pair safety
layer that never changes) and plots policy/value heat maps plus
RETURN/N_STEPS/SIZE_MEMORY progress curves.

Run via: python -m run.ch7.runner_hard_coded_fail
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch7.domain.trainer.trainer_one_step_td_q_learning_with_safety import (
    TrainerOneStepTdQLearningWithSafety,
)
from src.chapters.ch7.factory.safety_layer_factory_treasure import produce as produce_safety_layer_treasure
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure
from src.chapters.ch7.plotting.grid_plot_show_and_save_safe import show_and_save_plots

N_EPISODES = 10_000
LEARNING_RATE_START = 0.1
PROB_RAND_START = 0.9
NOF_DIGITS = 1


def main(n_episodes: int = N_EPISODES, learning_rate_start: float = LEARNING_RATE_START,
         prob_rand_start: float = PROB_RAND_START, show: bool = True):
    dependencies = treasure(n_episodes, learning_rate_start, prob_rand_start)
    safety_layer = produce_safety_layer_treasure(dependencies)
    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    axes = show_and_save_plots(dependencies, trainer.recorder, "safe_hard_codedfails", NOF_DIGITS)

    if show:
        plt.show()

    return dependencies, trainer, axes


if __name__ == "__main__":
    main()
