"""Static configuration for chapter 5's 1-D random-walk environment: the
absorbing fail/terminal-success position sets and the walk's x-bounds.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.implem.walk.state_walk import StateWalk

R_FAIL = -1.0
R_TERMINAL_NON_FAIL = 1.0
NON_TERMINAL_POSITIONS = [2, 3, 4]


@dataclass(frozen=True)
class RandomWalkParameters:
    terminal_non_fail_states: set[StateWalk]
    fail_states: set[StateWalk]
    x_min: int
    x_max: int

    def is_terminal_non_fail(self, state: StateWalk) -> bool:
        return state in self.terminal_non_fail_states

    def is_fail(self, state: StateWalk) -> bool:
        return state in self.fail_states

    def reward_at_terminal_pos(self, state: StateWalk) -> float:
        return R_FAIL if self.is_fail(state) else R_TERMINAL_NON_FAIL
