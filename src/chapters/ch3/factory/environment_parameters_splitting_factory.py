"""Builds the concrete 6x3 "splitting path" grid layout for chapter 3.

6 columns x 3 rows, actions restricted to {N, E, S}, a split state at
(2,1), and two goal states with rewards 1.0 and 0.0. No fail states.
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
