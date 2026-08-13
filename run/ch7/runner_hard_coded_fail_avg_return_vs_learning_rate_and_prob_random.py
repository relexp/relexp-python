"""Sweeps learning rate x initial exploration probability for the
hard-coded-fail Treasure variant, plotting mean +/- std of each run's
full-training average RETURN, one error-band curve per learning rate.

Computationally heavy at book scale (3 learning rates x 6 probabilities x
100 samples x 10,000 episodes = 18,000 full training runs) -- callers
doing a smoke check should pass drastically reduced arguments.

Run via: python -m run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random
"""
from __future__ import annotations

import statistics

import matplotlib.pyplot as plt

from src.chapters.ch7.domain.trainer.trainer_one_step_td_q_learning_with_safety import (
    TrainerOneStepTdQLearningWithSafety,
)
from src.chapters.ch7.factory.safety_layer_factory_treasure import produce as produce_safety_layer_treasure
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure
from src.core.plotting_rl.error_band_plotter import plot_error_band
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES = 10_000
N_SAMPLES = 100
LEARNING_RATES = (0.01, 0.1, 0.5)
PROB_STARTS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
Y_LABEL = "Average return"
X_LABEL = "Initial probability of random action"


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _average_return(n_episodes: int, learning_rate_start: float, prob_rand_start: float) -> float:
    dependencies = treasure(n_episodes, learning_rate_start, prob_rand_start)
    safety_layer = produce_safety_layer_treasure(dependencies)
    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()
    returns = trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)
    return statistics.mean(returns)


def main(n_episodes: int = N_EPISODES, n_samples: int = N_SAMPLES,
         learning_rates=LEARNING_RATES, prob_starts=PROB_STARTS, show: bool = True):
    results: dict[float, dict[float, list[float]]] = {}
    _, ax = plt.subplots()

    for lr in learning_rates:
        prob_results: dict[float, list[float]] = {}
        means: list[float] = []
        stds: list[float] = []
        for prob_start in prob_starts:
            values = [_average_return(n_episodes, lr, prob_start) for _ in range(n_samples)]
            prob_results[prob_start] = values
            means.append(statistics.mean(values))
            stds.append(_sample_std(values))
        results[lr] = prob_results
        plot_error_band(ax, list(prob_starts), means, stds, label=str(lr))

    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.legend()

    if show:
        plt.show()
    return results, ax


if __name__ == "__main__":
    main()
