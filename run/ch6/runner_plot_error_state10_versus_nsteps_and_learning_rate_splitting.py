"""Sweeps backup horizon x learning rate for the during-episode splitting
trainer, plotting mean +/- std of the within-run average RETURN vs. backup
horizon, one error-band line per learning rate.

The Java class/file name says "State10" but the actually-plotted quantity
-- and the y-axis label used in the Java plot itself -- is "Average
return", not a specific state's value (a documented Java naming
inconsistency, see ch6-analysis.md sections 3/10). This module translates
the ACTUAL behavior and keeps the literal filename only for traceability
to the Java source.

Run via: python -m run.ch6.runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting
"""
from __future__ import annotations

import statistics

import matplotlib.pyplot as plt

from src.chapters.ch6.domain.trainers.during_episode import TrainerStateActionControlDuringEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    learn_policy_splitting_during_epis,
)
from src.chapters.ch6.plotting.error_band_plotter import plot_error_band
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES = 100
LEARNING_RATES = (0.001, 0.01, 0.1)
N_STEPS = (1, 2, 3, 4, 5, 6)
N_SAMPLES = 100


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main(n_episodes: int = N_EPISODES, learning_rates=LEARNING_RATES, n_steps=N_STEPS,
         n_samples: int = N_SAMPLES, show: bool = True):
    results: dict[float, dict[int, list[float]]] = {}
    _, ax = plt.subplots()

    for lr in learning_rates:
        horizon_results: dict[int, list[float]] = {}
        means: list[float] = []
        stds: list[float] = []
        for horizon in n_steps:
            values = []
            for _ in range(n_samples):
                dependencies = learn_policy_splitting_during_epis(horizon, n_episodes, lr)
                trainer = TrainerStateActionControlDuringEpisode.of(dependencies)
                trainer.train()
                returns = trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)
                values.append(statistics.mean(returns))
            horizon_results[horizon] = values
            means.append(statistics.mean(values))
            stds.append(_sample_std(values))
        results[lr] = horizon_results
        plot_error_band(ax, list(n_steps), means, stds, label=str(lr))

    ax.set_xlabel("n")
    ax.set_ylabel("Average return")
    ax.legend()

    if show:
        plt.show()
    return results, ax


if __name__ == "__main__":
    main()
