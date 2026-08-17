"""The chapter's main DQN example: trains the inverted-pendulum agent,
evaluates it once greedily, and (if the evaluation succeeds) plots
training-progress curves, the single evaluation trajectory, and the
policy/value heat maps. Mirrors Java's early-return-without-plotting when
the evaluation fails.

Run via: python -m run.ch12.runner_pendulum_trainer
"""
from __future__ import annotations

import dataclasses
import time

import matplotlib.pyplot as plt

from src.chapters.ch12.domain.inv_pendulum.agent.pendulum_agent_evaluator import PendulumAgentEvaluator
from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import StartStateSupplierEnum
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_pendulum import TrainerPendulum
from src.chapters.ch12.factory import trainer_dependencies_factory
from src.chapters.ch12.factory.hyper_parameters_pendulum import FAIL_PEN_START_RANDOM
from src.chapters.ch12.plotting.pendulum_agent_memory_plotter import plot_heat_maps
from src.chapters.ch12.plotting.trainer_plotter_pendulum import (
    plot_action_values_at_origin,
    plot_evaluation_trajectory,
    plot_train_evolution,
)

HYPER_PAR = FAIL_PEN_START_RANDOM
TIME_MAX_EVAL = 10
ANGLE_START_EVAL = 0.4


def main(
        n_episodes: int | None = None,
        size_mini_batch: int | None = None,
        time_max_eval: float = TIME_MAX_EVAL,
        angle_start_eval: float = ANGLE_START_EVAL,
        show: bool = True,
):
    hp = HYPER_PAR
    if n_episodes is not None:
        hp = dataclasses.replace(hp, n_episodes=n_episodes)
    if size_mini_batch is not None:
        hp = dataclasses.replace(hp, size_mini_batch=size_mini_batch)

    dependencies = trainer_dependencies_factory.create_for_trainer_running(hp)
    trainer = TrainerPendulum.of(dependencies)
    evaluator = PendulumAgentEvaluator.of(dependencies)

    start = time.perf_counter()
    trainer.train()
    print(f"Time: {time.perf_counter() - start:.2f} s")

    is_fail = evaluator.evaluate(
        time_max_eval, StartStateSupplierEnum.GIVEN_ANGLE_ZERO_SPEED.of_start_angle(angle_start_eval))
    if is_fail:
        print("Pendulum failed!")
        return trainer, dependencies, evaluator, True, None, None, None, None

    progress_axes = plot_train_evolution(trainer.recorder)
    action_values_ax = plot_action_values_at_origin(trainer.recorder)
    eval_axes = plot_evaluation_trajectory(evaluator.recorder)
    heat_axes = plot_heat_maps(dependencies)

    if show:
        plt.show()

    return trainer, dependencies, evaluator, False, progress_axes, action_values_ax, eval_axes, heat_axes


if __name__ == "__main__":
    main()
