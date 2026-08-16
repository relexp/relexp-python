"""Explores the effect of the n-step horizon hyperparameter: for each step
horizon in ``1..n_max``, trains ``n_evals_per_n`` independently-seeded
agents and records each run's average return over its ENTIRE training
trajectory (not just the final episodes), then plots average return vs.
step horizon with a half-range error bar.

Run via: python -m run.ch11.runner_step_horizon_evaluator
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch11.domain.trainer.trainer_lunar_multi_step import TrainerLunarMultiStep
from src.chapters.ch11.factory.dependency_factory import produce
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default
from src.chapters.ch11.plotting.changing_horizon_plotter import plot_n_step_results
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES = 5000
N_EVALS_PER_N = 10
N_MAX = 20


def main(n_episodes: int = N_EPISODES, n_evals_per_n: int = N_EVALS_PER_N, n_max: int = N_MAX, show: bool = True):
    ep = produce_default()
    n_steps_list = list(range(1, n_max + 1))
    results = evaluate_n_steps(ep, n_steps_list, n_episodes, n_evals_per_n)
    ax = plot_n_step_results(n_steps_list, results)

    if show:
        plt.show()

    return results, ax


def evaluate_n_steps(ep, n_steps_list: list[int], n_episodes: int, n_evals_per_n: int) -> dict[int, list[float]]:
    results: dict[int, list[float]] = {n_steps: [] for n_steps in n_steps_list}
    for n_steps in n_steps_list:
        for _ in range(n_evals_per_n):
            dependencies = produce(ep, n_steps, n_episodes)
            trainer = TrainerLunarMultiStep.of(dependencies)
            trainer.train()
            sum_rewards_list = trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)
            results[n_steps].append(sum(sum_rewards_list) / len(sum_rewards_list))
    return results


if __name__ == "__main__":
    main()
