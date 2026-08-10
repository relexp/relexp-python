"""A single experience (transition) in a grid environment.

``of_sars`` (no next action) is used by Q-Learning's episode loop;
``of_sarsa`` (next action present) is used by Sarsa's, for its
on-policy target.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


@dataclass(frozen=True)
class ExperienceGrid:
    state: StateGrid
    action: ActionGrid
    step_return: StepReturnGrid
    action_next: Optional[ActionGrid] = None

    @staticmethod
    def of_sars(state: StateGrid, action: ActionGrid, sr: StepReturnGrid) -> "ExperienceGrid":
        return ExperienceGrid(state, action, sr, None)

    @staticmethod
    def of_sarsa(state: StateGrid, action: ActionGrid, sr: StepReturnGrid,
                 action_next: ActionGrid) -> "ExperienceGrid":
        return ExperienceGrid(state, action, sr, action_next)

    def is_action_next_present(self) -> bool:
        return self.action_next is not None

    def reward(self) -> float:
        return self.step_return.reward

    def is_transition_to_terminal(self) -> bool:
        return self.step_return.is_terminal

    def is_transition_to_fail(self) -> bool:
        return self.step_return.is_fail

    def state_next(self) -> StateGrid:
        return self.step_return.s_next
