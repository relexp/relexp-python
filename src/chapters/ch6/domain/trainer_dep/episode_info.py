"""A read-only view over one episode's experience list.

Shared low-level building block for both n-step-return code paths:
``ReturnCalculator`` (during-episode) and ``MultiStepResultsGeneratorGrid``
(after-episode / state-predictor) both depend on its reward-window slicing
and future-state/-action lookups.
"""
from __future__ import annotations

from typing import Optional

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid


class EpisodeInfo:
    def __init__(self, experiences: list[ExperienceGrid]) -> None:
        self.experiences = experiences

    @staticmethod
    def of(experiences: list[ExperienceGrid]) -> "EpisodeInfo":
        return EpisodeInfo(experiences)

    def end_experience(self) -> ExperienceGrid:
        return self.experiences[self.n_steps() - 1]

    def rewards(self) -> list[float]:
        return [e.reward() for e in self.experiences]

    def sum_rewards(self) -> float:
        return sum(self.rewards())

    def n_steps(self) -> int:
        return len(self.experiences)

    def experience_at_time(self, time_step: int) -> ExperienceGrid:
        return self.experiences[time_step]

    def reward_at_time(self, time_step: int) -> float:
        return self.experiences[time_step].reward()

    def state_new_at_time(self, time_step: int) -> StateGrid:
        return self.experiences[time_step].state_next()

    def action_new_at_time(self, time_step: int) -> Optional[ActionGrid]:
        return self.experiences[time_step].action_next

    def is_first_visit(self, sa: StateActionGrid, list_position: int) -> bool:
        i_first = next(
            (i for i, e in enumerate(self.experiences)
             if e.state == sa.state and e.action == sa.action),
            0,
        )
        return list_position == i_first

    def get_rewards(self, time: int, idx_end: int) -> list[float]:
        """Rewards in ``[time, min(idx_end - 1, n_experiences - 1)]``, inclusive."""
        n_experiences = self.n_steps()
        end = min(idx_end - 1, n_experiences - 1)
        return [self.reward_at_time(t) for t in range(time, end + 1)]

    def get_state_future_optional(self, idx_end: int) -> Optional[StateGrid]:
        return None if self.is_index_outside(idx_end) else self.state_new_at_time(idx_end - 1)

    def get_action_future_optional(self, idx_end: int) -> Optional[ActionGrid]:
        return None if self.is_index_outside(idx_end) else self.action_new_at_time(idx_end - 1)

    def is_index_outside(self, idx_end: int) -> bool:
        return idx_end > self.n_steps() - 1
