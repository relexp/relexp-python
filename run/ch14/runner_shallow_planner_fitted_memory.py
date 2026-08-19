"""Compares a shallow (depth-3) rollout planner's performance BEFORE and
AFTER a long memory is fitted, using the SAME shallow planner both times:
first, evaluate against the untrained memory (RBF weights start at zero,
so no ``LongMemoryZero`` swap is needed); then train a DEEPER (depth-10)
training-time planner's experience into the memory; then re-evaluate the
same shallow planner, now bootstrapped by the fitted memory. The point:
a shallow planner alone struggles, but the same shallow planner extended
by a fitted value estimate performs noticeably better.

Run via: python -m run.ch14.runner_shallow_planner_fitted_memory
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings
from src.chapters.ch14.domain.trainer.trainer import Trainer
from src.chapters.ch14.factory import factory_dependencies, factory_planner
from src.chapters.ch14.implem.pong.executor_pong import ExecutorPong
from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum
from src.chapters.ch14.plotting.memory_heat_map_plotter import plot_memory_heat_map
from src.chapters.ch14.plotting.recorder_plotter import plot_measures

HEAT_MAP_RESOLUTION = 100
N_TRIALS = 10
MAX_STEPS_PER_TRIAL = 200
DEPTH_EXECUTOR = 3


def main(
        max_episodes: int = 500,
        max_steps_per_episode: int = 3,
        size_mini_batch: int = 50,
        n_fits: int = 10,
        max_size_replay_buffer: int = 3000,
        n_trials: int = N_TRIALS,
        max_steps_per_trial: int = MAX_STEPS_PER_TRIAL,
        depth_executor: int = DEPTH_EXECUTOR,
        heat_map_resolution: int = HEAT_MAP_RESOLUTION,
        show: bool = False,
):
    trainer_settings = TrainerSettings(
        size_mini_batch=size_mini_batch,
        n_fits=n_fits,
        max_size_replay_buffer=max_size_replay_buffer,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        gamma=1.0,
        is_show_logging=False,
    )
    dependencies = factory_dependencies.for_running(trainer_settings)
    trainer = Trainer.of(dependencies)

    print("Execution of planner with untrained (zero) memory started")
    recorder_before, axes_before = _run_executor(dependencies, depth_executor, n_trials, max_steps_per_trial)

    print("Training started")
    trainer.train()
    print(f"Training finished. Time (s) = {trainer.time_in_seconds_as_string()}")

    memory_ax = plot_memory_heat_map(dependencies.long_memory, dependencies.env_settings, length=heat_map_resolution)

    print("Execution of planner with fitted long memory started")
    trainer.reset_timer()
    recorder_after, axes_after = _run_executor(dependencies, depth_executor, n_trials, max_steps_per_trial)
    print(f"Execution finished. Time (s) = {trainer.time_in_seconds_as_string()}")

    if show:
        plt.show()

    return dependencies, trainer, recorder_before, recorder_after, axes_before, axes_after, memory_ax


def _run_executor(dependencies, depth_executor: int, n_trials: int, max_steps_per_trial: int):
    shallow_planner = factory_planner.for_executor(depth_executor, dependencies.time_to_hit_calculator, dependencies.trainer_settings)
    executor = ExecutorPong.of(dependencies, shallow_planner)
    executor.execute(n_trials, max_steps_per_trial)
    axes = plot_measures(executor.recorder, [MeasuresCombLPEnum.N_STEPS, MeasuresCombLPEnum.SUM_REWARDS])
    return executor.recorder, axes


if __name__ == "__main__":
    main(show=True)
