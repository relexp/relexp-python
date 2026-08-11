"""Converts a raw experience list into one ``MultiStepResultGrid`` per step.

``MultiStepResultsGrid`` (Java's thin ``List`` wrapper) is simplified away
here -- a plain ``list[MultiStepResultGrid]`` already provides everything it
added beyond ``size()``/``resultAtStep(i)``.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.episode_info import EpisodeInfo
from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.util.math_util import discounted_sum


class MultiStepResultsGeneratorGrid:
    def __init__(self, dependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "MultiStepResultsGeneratorGrid":
        return MultiStepResultsGeneratorGrid(dependencies)

    def generate(self, experiences: list[ExperienceGrid]) -> list[MultiStepResultGrid]:
        info = EpisodeInfo.of(experiences)
        return [self._create_result_at_time(time, info) for time in range(info.n_steps())]

    def _create_result_at_time(self, time: int, info: EpisodeInfo) -> MultiStepResultGrid:
        params = self.dependencies.trainer_parameters
        idx_end = time + params.backup_horizon
        rewards = info.get_rewards(time, idx_end)
        reward_sum = discounted_sum(rewards, params.gamma)
        state_future = info.get_state_future_optional(idx_end)
        action_future = info.get_action_future_optional(idx_end)
        e = info.experience_at_time(time)
        return MultiStepResultGrid(
            state=e.state, action=e.action, sum_rewards=reward_sum,
            state_future=state_future, action_future=action_future,
        )
