"""Runnable example: Monte Carlo state-value evaluation of a fully
random fixed policy on chapter 5's 1-D random walk, producing a
single-row heat map of the learned per-position values.

Run via: python -m run.ch5.runner_policy_evaluation_walk
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.state_policy_evaluation_mc import StatePolicyEvaluationMc
from src.chapters.ch5.factory.grid_parameters_walk_factory import produce as produce_walk_parameters
from src.chapters.ch5.factory.walk_dependencies_factory import N_ITERATIONS, produce as produce_dependencies
from src.chapters.ch5.plotting.heat_map_walk import plot_walk_values


def main(n_iterations: int = N_ITERATIONS, show: bool = True) -> tuple[EvaluatorDependencies, plt.Axes]:
    dependencies = produce_dependencies(n_iterations=n_iterations)
    evaluator = StatePolicyEvaluationMc.of(dependencies)
    evaluator.evaluate()

    parameters = produce_walk_parameters()
    ax = plot_walk_values(dependencies.state_memory, parameters)
    ax.set_title("Walk")

    if show:
        plt.show()

    return dependencies, ax


if __name__ == "__main__":
    main()
