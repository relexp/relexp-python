"""Static layout/reward configuration for the chapter-3 "splitting path" grid.

A frozen dataclass; always constructed via
``factory.environment_parameters_splitting_factory.produce()``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class EnvironmentParametersSplitting:
    pos_x_min_max: tuple[int, int]
    pos_y_min_max: tuple[int, int]
    valid_actions: list[ActionGrid]
    terminal_non_fail_states: set[StateGrid]
    fail_states: set[StateGrid]
    wall_states: set[StateGrid]
    split_state: frozenset[StateGrid]
    states_except_split: set[StateGrid]
    reward_at_goal_pos: Callable[[StateGrid], float]
    reward_at_fail_pos: float
    reward_move: float
