"""Static layout/reward configuration for the Treasure Hunt grid.

Java reference: chapters.ch4.implem.treasure.core.EnvironmentParametersTreasure
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\core\\
 EnvironmentParametersTreasure.java)

Unlike Cliff's/Road's terminal reward (a plain float), Treasure's
``reward_at_goal_pos`` is a per-state reward FUNCTION (Java:
``Function<StateGrid, Double>``) -- translated as
``Callable[[StateGrid], float]``, since the small (10) and big (100)
treasures pay different amounts (ch4-analysis.md section 6).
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
