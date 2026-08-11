"""Sweeps backup horizon for the random-at-split, non-learning policy under
``TrainerStatePredictor``, plotting mean +/- std of the estimated value of
state (0,1) vs. horizon -- demonstrates bias/variance reduction as the
backup horizon grows.

Run via: python -m run.ch6.runner_trainer_state_predictor_splitting
"""
from __future__ import annotations

import statistics

import matplotlib.pyplot as plt

from src.chapters.ch6.domain.trainers.state_predictor import TrainerStatePredictor
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_random_policy_splitting,
)
from src.chapters.ch6.plotting.error_band_plotter import plot_error_band
from src.core.gridrl.state_grid import StateGrid

N_EPISODES = 200
LEARNING_RATE_START = 0.1
HORIZONS = (1, 2, 3, 4, 5)
N_SAMPLES = 50


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main(n_episodes: int = N_EPISODES, horizons=HORIZONS, n_samples: int = N_SAMPLES,
         learning_rate_start: float = LEARNING_RATE_START, show: bool = True):
    results: dict[int, list[float]] = {}
    means: list[float] = []
    stds: list[float] = []

    for horizon in horizons:
        values = []
        for _ in range(n_samples):
            dependencies = given_random_policy_splitting(horizon, n_episodes, learning_rate_start)
            trainer = TrainerStatePredictor.of(dependencies)
            trainer.train()
            values.append(dependencies.agent.read(StateGrid.of(0, 1)))
        results[horizon] = values
        means.append(statistics.mean(values))
        stds.append(_sample_std(values))

    _, ax = plt.subplots()
    plot_error_band(ax, list(horizons), means, stds)
    ax.set_xlabel("n")
    ax.set_ylabel("Value state (x,y)=(0,1)")

    if show:
        plt.show()
    return results, ax


if __name__ == "__main__":
    main()
