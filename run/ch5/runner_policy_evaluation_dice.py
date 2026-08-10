"""Runnable example: Monte Carlo state-action evaluation of chapter 5's
dice game under ``PolicyDice``, producing two per-action heat maps and a
smoothed fitting-error line chart.

The shipped configuration (``prob_random_action=1.0``) makes the policy
effectively fully random rather than epsilon-greedy -- see
ch5-conversion-notes.md. Java's runner saves both heat maps to chapter
9's picture folder (``ConfigFactory.pathPicsConfig().ch9()``), almost
certainly a copy-paste bug; this Python runner has no per-chapter
save-path config to inherit that bug into, so it simply returns the
``Axes`` objects for the caller to display/save under chapter 5.

Run via: python -m run.ch5.runner_policy_evaluation_dice
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.state_action_policy_evaluation_mc import (
    StateActionPolicyEvaluationMc,
)
from src.chapters.ch5.factory.dice_dependencies_factory import N_ITERATIONS, produce as produce_dependencies
from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.plotting.error_vs_iteration_plotter import plot_error_vs_iteration
from src.chapters.ch5.plotting.heat_map_dice import plot_dice_values

LENGTH_WINDOW = 2500


def main(n_iterations: int = N_ITERATIONS, show: bool = True) -> tuple[EvaluatorDependencies, list[plt.Axes]]:
    dependencies = produce_dependencies(n_iterations=n_iterations)
    evaluator = StateActionPolicyEvaluationMc.of(dependencies)
    evaluator.evaluate()

    ax_t = plot_dice_values(dependencies.state_action_memory, ActionDice.T)
    ax_t.set_title(f"Dice{ActionDice.T.value}")
    ax_s = plot_dice_values(dependencies.state_action_memory, ActionDice.S)
    ax_s.set_title(f"Dice{ActionDice.S.value}")
    ax_error = plot_error_vs_iteration(dependencies.error_list, window_length=LENGTH_WINDOW)
    ax_error.set_title("error-vs-fit-dice")

    if show:
        plt.show()

    return dependencies, [ax_t, ax_s, ax_error]


if __name__ == "__main__":
    main()
