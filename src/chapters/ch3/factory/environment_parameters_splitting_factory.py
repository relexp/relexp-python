"""Builds the concrete 6x3 "splitting path" grid layout for chapter 3.

Java reference: chapters.ch3.factory.EnvironmentParametersSplittingFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\factory\\EnvironmentParametersSplittingFactory.java)

Grid layout preserved exactly (see ch3-analysis.md section 6):
* 6 columns x 3 rows (x in [0,5], y in [0,2]).
* Valid actions restricted to {N, E, S} -- West is commented out in Java
  ("not possible").
* Walls: all of row y=2 for x in [0,1]; all of row y=1 for x in [3,5];
  all of row y=0 for x in [0,1].
* Split state: (2,1).
* Goal (terminal, non-fail) states: (5,2) reward 1.0, (5,0) reward 0.0.
* No fail states.
* Move reward 0.0 everywhere.
"""
from __future__ import annotations

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

REWARD_COIN = 1.0
REWARD_NO_COIN = 0.0
REWARD_FAIL = 0.0
REWARD_MOVE = 0.0

COIN_GOAL = StateGrid.of(5, 2)


def produce() -> EnvironmentParametersSplitting:
    return EnvironmentParametersSplitting(
        pos_x_min_max=(0, 5),
        pos_y_min_max=(0, 2),
        valid_actions=[ActionGrid.N, ActionGrid.E, ActionGrid.S],
        terminal_non_fail_states=_goal_states(),
        fail_states=_fail_states(),
        wall_states=_wall_states(),
        split_state=frozenset({StateGrid.of(2, 1)}),
        states_except_split=_states_except_split(),
        reward_at_goal_pos=lambda s: REWARD_COIN if s == COIN_GOAL else REWARD_NO_COIN,
        reward_at_fail_pos=REWARD_FAIL,
        reward_move=REWARD_MOVE,
    )


def _wall_states() -> set[StateGrid]:
    walls: set[StateGrid] = set()
    walls |= _states_min_max_x_at_y(0, 1, 2)
    walls |= _states_min_max_x_at_y(3, 5, 1)
    walls |= _states_min_max_x_at_y(0, 1, 0)
    return walls


def _fail_states() -> set[StateGrid]:
    return set()


def _goal_states() -> set[StateGrid]:
    return {StateGrid.of(5, 2), StateGrid.of(5, 0)}


def _states_except_split() -> set[StateGrid]:
    return {
        StateGrid.of(0, 1), StateGrid.of(1, 1),
        StateGrid.of(2, 2), StateGrid.of(3, 2), StateGrid.of(4, 2),
        StateGrid.of(2, 0), StateGrid.of(3, 0), StateGrid.of(4, 0),
    }


def _states_min_max_x_at_y(min_x: int, max_x: int, y: int) -> set[StateGrid]:
    return {StateGrid.of(x, y) for x in range(min_x, max_x + 1)}
