"""Builds one ``ProgressMeasures`` per episode for the after-episode trainer.

``td_error`` is the average ``|target - Q(s,a)|`` over the episode's steps;
``td_best_action`` is the average ``|target - Q(s, greedy_action)|`` --
i.e. against the greedy action's value, not the action actually taken.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.episode_grid_info import EpisodeGridInfo
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures


class ProgressMeasureExtractorMultiStep:
    def __init__(self, dependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "ProgressMeasureExtractorMultiStep":
        return ProgressMeasureExtractorMultiStep(dependencies)

    def get_progress_measures(self, experiences: list[ExperienceGrid],
                               ms_results: list[MultiStepResultGrid]) -> ProgressMeasures:
        agent = self.dependencies.agent
        td_list: list[float] = []
        td_best_action_list: list[float] = []
        for experience, ms in zip(experiences, ms_results):
            value_sa = agent.read(experience.state, experience.action)
            value_best_action = agent.read(experience.state)
            value_target = agent.calculate_value_target(ms)
            td_list.append(abs(value_target - value_sa))
            td_best_action_list.append(abs(value_target - value_best_action))

        info = EpisodeGridInfo.of(experiences)
        return ProgressMeasures(
            sum_rewards=info.sum_rewards(),
            n_steps=info.n_steps(),
            td_error=sum(td_list) / len(td_list),
            td_best_action=sum(td_best_action_list) / len(td_best_action_list),
        )
