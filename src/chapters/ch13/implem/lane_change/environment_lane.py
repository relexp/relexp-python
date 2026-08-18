"""The lane-change environment: a constant-speed, constant-wheelbase
kinematic bicycle model, explicit forward-Euler integration where the
JUST-updated heading angle feeds the same step's position integration
(semi-implicit ordering, in the spirit of chapter 12's pendulum). Reward
is three additive, independent terms: a penalty for any change in the
heading-angle time derivative (a proxy for "changed the steering angle",
since the derivative is recomputed fresh from the action every step, not
carried over), a bonus for landing within margin of the target lane
position, and a fail penalty for leaving ``[y_pos_ditch, 0]``.
"""
from __future__ import annotations

import math

from src.chapters.ch13.domain.environment.step_return import StepReturn
from src.chapters.ch13.implem.lane_change.action_lane import ActionLane
from src.chapters.ch13.implem.lane_change.lane_change_parameters import LaneChangeParameters
from src.chapters.ch13.implem.lane_change.state_lane import StateLane
from src.core.util.math_util import is_equal_doubles

TINY = 0.01


class EnvironmentLane:
    def __init__(self, parameters: LaneChangeParameters):
        self.parameters = parameters

    @staticmethod
    def create(parameters: LaneChangeParameters) -> "EnvironmentLane":
        return EnvironmentLane(parameters)

    def step(self, state: StateLane, action: ActionLane) -> StepReturn[StateLane]:
        new_state = self._next_state(state, action)
        is_fail = self._is_fail(new_state)
        is_terminal = self._is_terminal_state(new_state, is_fail)
        reward = self._calculate_reward(is_fail, state, new_state)
        return StepReturn(new_state, is_terminal, is_fail, reward)

    def _next_state(self, state: StateLane, action: ActionLane) -> StateLane:
        p = self.parameters
        dt = p.time_step
        heading_angle_dot = p.speed / p.wheel_base * math.tan(action.steering_angle)
        heading_angle = state.heading_angle + heading_angle_dot * dt
        x_dot = p.speed * math.cos(heading_angle)
        y_dot = p.speed * math.sin(heading_angle)
        x = state.x + x_dot * dt
        y = state.y + y_dot * dt
        time = state.time + dt
        return StateLane.of_with_time(x, y, heading_angle_dot, heading_angle, time)

    def _is_fail(self, state: StateLane) -> bool:
        return state.y > 0 or state.y < self.parameters.y_pos_ditch

    def _is_terminal_state(self, state: StateLane, is_fail: bool) -> bool:
        return state.time >= self.parameters.time_max or is_fail

    def _calculate_reward(self, is_fail: bool, old_state: StateLane, new_state: StateLane) -> float:
        p = self.parameters
        reward_heading_dot_change = (0.0 if self._is_same_heading_time_derivative(old_state, new_state)
                                      else p.r_change_steering)
        reward_correct_y_pos = p.r_correct_y_pos if p.is_desired_y_position_reached(new_state) else 0.0
        reward_fail = p.r_fail if is_fail else 0.0
        return reward_heading_dot_change + reward_correct_y_pos + reward_fail

    def _is_same_heading_time_derivative(self, old_state: StateLane, new_state: StateLane) -> bool:
        return is_equal_doubles(old_state.heading_angle_dot, new_state.heading_angle_dot, TINY)
