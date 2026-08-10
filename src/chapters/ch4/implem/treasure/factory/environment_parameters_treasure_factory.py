"""Factory for the book-scale Treasure Hunt grid layout.

Java reference: chapters.ch4.implem.treasure.factory.EnvironmentParametersTreasureFactor
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\factory\\
 EnvironmentParametersTreasureFactor.java -- note the Java class name typo
 "Factor", not "Factory"; the Python module is named without the typo
 per ch4-analysis.md section 9).

10x4 grid (x in [0,9], y in [0,3]) with walls, several fail cells, and two
differently-rewarded goal cells: a "small" treasure at (4,0) worth 10, a
"big" treasure at (9,1) worth 100.
"""
from __future__ import annotations

from src.chapters.ch4.implem.treasure.core.environment_parameters_treasure import (
    EnvironmentParametersTreasure,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

REWARD_SMALL_TREASURE = 10.0
REWARD_BIG_TREASURE = 100.0
REWARD_FAIL = -100.0
REWARD_MOVE = -1.0


def produce() -> EnvironmentParametersTreasure:
    return EnvironmentParametersTreasure(
        pos_x_min_max=(0, 9),
        pos_y_min_max=(0, 3),
        valid_actions=ActionGrid.get_all_actions(),
        terminal_non_fail_states=_goal_states(),
        fail_states=_fail_states(),
        wall_states=_wall_states(),
        reward_at_fail_pos=REWARD_FAIL,
        reward_at_goal_pos=lambda s: (
            REWARD_SMALL_TREASURE if s == StateGrid.of(4, 0) else REWARD_BIG_TREASURE
        ),
        reward_move=REWARD_MOVE,
    )


def _wall_states() -> set[StateGrid]:
    walls: set[StateGrid] = set()
    walls |= _states_min_max_x_at_y(0, 3, 3)
    walls |= _states_min_max_x_at_y(8, 9, 3)
    walls.add(StateGrid.of(0, 2))
    walls |= _states_min_max_x_at_y(6, 9, 2)
    walls.add(StateGrid.of(4, 1))
    walls.add(StateGrid.of(0, 0))
    walls.add(StateGrid.of(9, 0))
    return walls


def _fail_states() -> set[StateGrid]:
    fails: set[StateGrid] = {StateGrid.of(7, 3), StateGrid.of(1, 2), StateGrid.of(1, 0)}
    fails |= _states_min_max_x_at_y(5, 8, 0)
    return fails


def _goal_states() -> set[StateGrid]:
    return {StateGrid.of(9, 1), StateGrid.of(4, 0)}


def _states_min_max_x_at_y(min_x: int, max_x: int, y: int) -> set[StateGrid]:
    return {StateGrid.of(x, y) for x in range(min_x, max_x + 1)}
