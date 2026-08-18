"""Fixed configuration for the lane-change scenario: the kinematic bicycle
model's wheelbase/speed, the episode's time budget, the target lane
position and its tolerance margin, the ditch boundary, and the reward
terms.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch13.implem.lane_change.state_lane import StateLane
from src.core.util.math_util import is_equal_doubles


@dataclass(frozen=True)
class LaneChangeParameters:
    wheel_base: float
    speed: float  # m/s
    time_max: float  # s
    y_pos_desired: float  # m
    y_pos_desired_margin: float  # m
    y_pos_ditch: float  # m
    r_fail: float
    r_change_steering: float
    r_correct_y_pos: float
    time_step: float

    def is_desired_y_position_reached(self, new_state: StateLane) -> bool:
        return is_equal_doubles(new_state.y, self.y_pos_desired, self.y_pos_desired_margin)
