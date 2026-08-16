"""Evaluates a trained agent's failure rate over many non-exploring
episodes, and plots a single simulated episode's acceleration/speed/
position over time (all three sharing one time axis/y-scale).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch11.domain.trainer.episode_creator import EpisodeCreator
from src.chapters.ch11.domain.trainer.episode_info import EpisodeInfo
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import (
    StartStateSupplierI,
    TrainerDependencies,
)
from src.core.gadget.cond.counter import Counter

X_LABEL = "Time (s)"


@dataclass(frozen=True)
class AgentEvaluator:
    dependencies: TrainerDependencies

    @staticmethod
    def of(
            dependencies: TrainerDependencies,
            start_state_supplier: Optional[StartStateSupplierI] = None,
    ) -> "AgentEvaluator":
        if start_state_supplier is not None:
            dependencies = dataclasses.replace(dependencies, start_state_supplier=start_state_supplier)
        return AgentEvaluator(dependencies)

    def fraction_fails(self, n_evals: int) -> float:
        creator = EpisodeCreator.of(self.dependencies)
        fail_counter = Counter.empty()
        eval_counter = Counter.of_max_count(n_evals)
        while eval_counter.is_not_exceeded():
            experiences = creator.create_not_exploring()
            info = EpisodeInfo.of(experiences)
            if info.end_experience().is_transition_to_fail():
                fail_counter.increase()
            eval_counter.increase()
        return fail_counter.count / n_evals

    def plot_simulation(self, ax: Optional[matplotlib.axes.Axes] = None) -> matplotlib.axes.Axes:
        creator = EpisodeCreator.of(self.dependencies)
        experiences = creator.create_not_exploring()
        ep = self.dependencies.environment.parameters
        info = EpisodeInfo.of(experiences)
        times = info.times(ep.dt)
        accelerations = info.accelerations(self.dependencies.environment)
        speeds = info.speeds()
        positions = info.positions()

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(times, accelerations, color="black", label="Acc. (m/s2)")
        ax.plot(times, speeds, color="gray", label="Speed (m/s)")
        ax.plot(times, positions, color="lightgray", label="Pos (m)")
        ax.set_xlabel(X_LABEL)
        ax.legend()
        return ax
