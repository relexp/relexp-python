"""Static layout/reward configuration for the Treasure Hunt grid.

The goal reward is a per-state function (not a constant), since the
small and big treasures pay different amounts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class EnvironmentParametersTreasure:
    pos_x_min_max: tuple[int, int]
    pos_y_min_max: tuple[int, int]
    valid_actions: list[ActionGrid]
    terminal_non_fail_states: set[StateGrid]
    fail_states: set[StateGrid]
    wall_states: set[StateGrid]
    reward_at_fail_pos: float
    reward_at_goal_pos: Callable[[StateGrid], float]
    reward_move: float
