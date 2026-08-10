"""Factory for the book-scale Blocked Road Lane grid layout.

4x2 grid with actions {N, E, S} (no reverse); terminal at (3,0), fail
at (3,1). A stochastic-fail-reward variant is also provided.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.blocked_road_lane.core.environment_parameters_road import (
    EnvironmentParametersRoad,
)
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


def produce_road_fixed_fail_reward() -> EnvironmentParametersRoad:
    return EnvironmentParametersRoad(
        pos_x_min_max=(0, 3),
        pos_y_min_max=(0, 1),
        valid_actions=[ActionGrid.N, ActionGrid.E, ActionGrid.S],
        terminal_non_fail_states={StateGrid.of(3, 0)},
        fail_states={StateGrid.of(3, 1)},
        reward_at_fail_pos=MeanAndStd.of(-100.0, 0.0),
        reward_move=-1.0,
    )


def produce_road_random_reward() -> EnvironmentParametersRoad:
    return dataclasses.replace(
        produce_road_fixed_fail_reward(), reward_at_fail_pos=MeanAndStd.of(-100.0, 30.0))
