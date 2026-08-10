"""Static layout/reward configuration for the Cliff Walk grid.

A frozen dataclass; construction always goes through
``factory.factory_environment_parameters_cliff.produce()``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class EnvironmentParametersCliff:
    pos_x_min_max: tuple[int, int]
    pos_y_min_max: tuple[int, int]
    valid_actions: list[ActionGrid]
    terminal_non_fail_states: set[StateGrid]
    fail_states: set[StateGrid]
    reward_at_fail_pos: float
    reward_at_goal_pos: float
    reward_move: float
