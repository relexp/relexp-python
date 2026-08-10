"""Factory for the book-scale Cliff Walk grid layout.

Java reference: chapters.ch4.implem.cliff_walk.factory.FactoryEnvironmentParametersCliff
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\factory\\
 FactoryEnvironmentParametersCliff.java)

11x4 grid (x in [0,10], y in [0,3]); fail states (the "cliff") along
row y=0 for x in [1,9]; single goal (terminal, non-fail) at (10,0).
"""
from __future__ import annotations

from src.chapters.ch4.implem.cliff_walk.core.environment_parameters_cliff import (
    EnvironmentParametersCliff,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

MIN_X_CLIFF = 0
MIN_Y_CLIFF = 0
MAX_X_CLIFF = 10
MAX_Y_CLIFF = 3


def produce() -> EnvironmentParametersCliff:
    fail_states = {StateGrid.of(x, MIN_Y_CLIFF) for x in range(1, MAX_X_CLIFF)}
    return EnvironmentParametersCliff(
        pos_x_min_max=(MIN_X_CLIFF, MAX_X_CLIFF),
        pos_y_min_max=(MIN_Y_CLIFF, MAX_Y_CLIFF),
        valid_actions=[ActionGrid.N, ActionGrid.E, ActionGrid.S, ActionGrid.W],
        terminal_non_fail_states={StateGrid.of(MAX_X_CLIFF, MIN_Y_CLIFF)},
        fail_states=fail_states,
        reward_at_fail_pos=-100.0,
        reward_at_goal_pos=10.0,
        reward_move=-1.0,
    )
