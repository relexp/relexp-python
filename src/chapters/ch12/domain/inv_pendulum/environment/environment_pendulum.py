"""Symplectic-Euler inverted-pendulum physics.

Uses the NEW angular speed to update the angle (``angleNew = angle +
angleSpdNew*dt``, not the pre-step speed) -- this is the "symplectic"
(semi-implicit Euler) part, more stable than plain explicit Euler. Reward
is computed from the NEW state's angular speed, not the pre-step one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.environment.step_return_pendulum import StepReturnPendulum


@dataclass
class EnvironmentPendulum:
    parameters: PendulumParameters

    @staticmethod
    def of(parameters: PendulumParameters) -> "EnvironmentPendulum":
        return EnvironmentPendulum(parameters)

    def step(self, state: StatePendulum, action: ActionPendulum) -> StepReturnPendulum:
        state_new = self._get_state_new(state, action)
        is_fail = abs(state_new.angle) > self.parameters.angle_max
        is_terminal = is_fail or state.n_steps >= self.parameters.max_steps()
        reward = self._get_reward(action, state_new, is_fail)
        return StepReturnPendulum(state_new=state_new, is_fail=is_fail, is_terminal=is_terminal, reward=reward)

    def _get_reward(self, action: ActionPendulum, state_new: StatePendulum, is_fail: bool) -> float:
        pp = self.parameters
        d_e = abs(action.torque * state_new.angular_speed) * pp.dt
        return pp.lambda_en_loss * -d_e + pp.lambda_fail * (pp.reward_fail if is_fail else 0.0)

    def _get_state_new(self, state: StatePendulum, action: ActionPendulum) -> StatePendulum:
        pp = self.parameters
        angle = state.angle
        angle_spd = state.angular_speed
        angle_acc = (action.torque + pp.length / 2 * math.sin(angle) * pp.m * pp.g) / pp.inertia
        angle_spd_new = angle_spd + angle_acc * pp.dt
        angle_new = angle + angle_spd_new * pp.dt
        return StatePendulum.of(angle_new, angle_spd_new, state.n_steps + 1)
