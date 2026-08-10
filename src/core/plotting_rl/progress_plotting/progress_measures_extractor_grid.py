"""Builds one ``ProgressMeasures`` from a single episode's experiences.

Determines the "TD error" curve plotted by every ch4 runner. ``td``
compares the target against the state-action value being updated, while
``td_best_action`` compares against the state's best-action value.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.gridrl.episode_grid_info import EpisodeGridInfo
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures

if TYPE_CHECKING:
    from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies


@dataclass
class ProgressMeasuresExtractorGrid:
    dependencies: "TrainerGridDependencies"

    @staticmethod
    def of(dependencies: "TrainerGridDependencies") -> "ProgressMeasuresExtractorGrid":
        return ProgressMeasuresExtractorGrid(dependencies)

    def produce(self, experiences: list[ExperienceGrid]) -> ProgressMeasures:
        agent = self.dependencies.agent
        td_list: list[float] = []
        td_best_action_list: list[float] = []
        for experience in experiences:
            value_sa = agent.read(experience.state, experience.action)
            value_best_action = agent.read_value(experience.state)
            value_target = agent.calculate_value_target(experience)
            td_list.append(abs(value_target - value_sa))
            td_best_action_list.append(abs(value_target - value_best_action))

        info = EpisodeGridInfo.of(experiences)
        return ProgressMeasures(
            sum_rewards=info.sum_rewards(),
            n_steps=info.n_steps(),
            td_error=statistics.mean(td_list),
            td_best_action=statistics.mean(td_best_action_list),
        )
