"""Static layout/reward configuration for the Blocked Road Lane environment.

Java reference: chapters.ch4.implem.blocked_road_lane.core.EnvironmentParametersRoad
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\core\\
 EnvironmentParametersRoad.java)

``reward_at_fail_pos`` is a ``MeanAndStd`` (not a plain float) -- the fail
reward can be sampled stochastically from ``Normal(mean, std)``
(ch4-analysis.md section 4/6).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class EnvironmentParametersRoad:
    pos_x_min_max: tuple[int, int]
    pos_y_min_max: tuple[int, int]
    valid_actions: list[ActionGrid]
    terminal_non_fail_states: set[StateGrid]
    fail_states: set[StateGrid]
    reward_at_fail_pos: MeanAndStd
    reward_move: float
