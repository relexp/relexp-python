"""Runnable example: chapter 5's headline Monte Carlo vs. TD comparison.

Runs first-visit Monte Carlo state-value evaluation (chapter 5, via
``StatePolicyEvaluationMc``) and chapter 3's own one-step TD-style
evaluation (``PolicyEvaluatorSplittingPath``) on the SAME splitting-path
environment under the optimal policy, then plots both smoothed
fitting-error curves together -- the direct pedagogical point of the
chapter.

Run via: python -m run.ch5.runner_plot_error_versus_iteration_for_splitting_path
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch3.factory.evaluator_dependencies_factory import produce as produce_td_dependencies
from src.chapters.ch3.implem.evaluator_dependencies import EvaluatorDependencies as EvaluatorDependenciesTd
from src.chapters.ch3.implem.policy_evaluator_splitting_path import PolicyEvaluatorSplittingPath
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyOptimal
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.chapters.ch5.domain.policy_evaluator.state_policy_evaluation_mc import StatePolicyEvaluationMc
from src.chapters.ch5.factory.splitting_dependencies_factory import produce_optimal_policy
from src.chapters.ch5.implem.splitting.start_state_supplier_random_splitting import (
    StartStateSupplierRandomSplitting,
)
from src.chapters.ch5.plotting.error_vs_iteration_plotter import plot_mc_vs_td_error

LEARNING_RATE = 0.01
GAMMA = 1.0
N_ITERATIONS_MC = 20_000
N_FITS_TD = 10_000
N_FITS_MAX_PLOTTING = 10_000
LENGTH_WINDOW = 100


def main(
    n_iterations_mc: int = N_ITERATIONS_MC,
    n_fits_td: int = N_FITS_TD,
    show: bool = True,
) -> tuple[EvaluatorDependencies, EvaluatorDependenciesTd, plt.Axes]:
    dependencies_mc = _evaluate_mc(n_iterations_mc)
    dependencies_td = _evaluate_td(n_fits_td)

    ax = plot_mc_vs_td_error(
        _cut(dependencies_mc.error_list),
        _cut(dependencies_td.error_list),
        window_length=LENGTH_WINDOW,
    )
    ax.set_title("error-vs-fit-mc-td")

    if show:
        plt.show()

    return dependencies_mc, dependencies_td, ax


def _evaluate_mc(n_iterations_mc: int) -> EvaluatorDependencies:
    settings = EvaluatorSettings.of((LEARNING_RATE, LEARNING_RATE), GAMMA, n_iterations_mc)
    dependencies = produce_optimal_policy(settings)
    dependencies.start_state_supplier = StartStateSupplierRandomSplitting.create()
    StatePolicyEvaluationMc.of(dependencies).evaluate()
    return dependencies


def _evaluate_td(n_fits_td: int) -> EvaluatorDependenciesTd:
    dependencies = produce_td_dependencies(n_fits_td)
    policy = SplittingPathPolicyOptimal.of(dependencies.environment.parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    return dependencies


def _cut(error_list: list[float]) -> list[float]:
    return error_list[: min(N_FITS_MAX_PLOTTING, len(error_list))]


if __name__ == "__main__":
    main()
