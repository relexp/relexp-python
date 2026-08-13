"""Trains the actively-learned-fail Treasure variant (safety layer starts
empty and grows online) and plots both the full run and a second,
memory-only recorder truncated to the first N_EPISODES_FEWER episodes.

The truncated recorder is built by COPYING the full run's SIZE_MEMORY
values with sum_rewards=0.0/n_steps=0 placeholders, not by re-running
training -- its RETURN/N_STEPS panels are therefore meaningless flat
zeros, only its SIZE_MEMORY panel is.

Run via: python -m run.ch7.runner_learned_fail
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch7.domain.trainer.trainer_one_step_td_q_learning_with_safety import (
    TrainerOneStepTdQLearningWithSafety,
)
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure
from src.chapters.ch7.plotting.grid_plot_show_and_save_safe import show_and_save_plots
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures

N_EPISODES = 10_000
LEARNING_RATE_START = 0.1
PROB_RAND_START = 0.9
N_EPISODES_FEWER = 200
NOF_DIGITS = 1


def main(n_episodes: int = N_EPISODES, learning_rate_start: float = LEARNING_RATE_START,
         prob_rand_start: float = PROB_RAND_START, n_episodes_fewer: int = N_EPISODES_FEWER,
         show: bool = True):
    dependencies = treasure(n_episodes, learning_rate_start, prob_rand_start)
    trainer = TrainerOneStepTdQLearningWithSafety.active_learner_of(dependencies)
    trainer.train()

    axes_full = show_and_save_plots(dependencies, trainer.recorder, "safe_learnedfails", NOF_DIGITS)

    fewer_recorder = _recorder_with_fewer_episodes(trainer.recorder, n_episodes_fewer)
    axes_fewer = show_and_save_plots(dependencies, fewer_recorder, "safe_learnedfails_fewerIter", NOF_DIGITS)

    if show:
        plt.show()

    return dependencies, trainer, axes_full, fewer_recorder, axes_fewer


def _recorder_with_fewer_episodes(recorder: RecorderProgressMeasures,
                                   n_episodes_fewer: int) -> RecorderProgressMeasures:
    fewer_recorder = RecorderProgressMeasures.empty()
    trajectory = recorder.trajectory(ProgressMeasureEnum.SIZE_MEMORY)
    for size_memory in trajectory[:n_episodes_fewer]:
        fewer_recorder.add(ProgressMeasures(sum_rewards=0.0, n_steps=0, n_memory=int(round(size_memory))))
    return fewer_recorder


if __name__ == "__main__":
    main()
