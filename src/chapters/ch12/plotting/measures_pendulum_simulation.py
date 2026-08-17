"""One recorded step of a single pendulum simulation/evaluation run --
the source data for the evaluation-trajectory charts and the policy/value
heat maps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum


@dataclass(frozen=True)
class MeasuresPendulumSimulation:
    time: float
    angle: float
    angular_speed: float
    torque: float
    max_angle: float = 0.0

    @staticmethod
    def of(state: StatePendulum, action: ActionPendulum, parameters: PendulumParameters) -> "MeasuresPendulumSimulation":
        return MeasuresPendulumSimulation(
            time=state.n_steps * parameters.dt,
            angle=state.angle,
            angular_speed=state.angular_speed,
            torque=action.torque,
            max_angle=parameters.angle_max,
        )

    def time_in_millis(self) -> float:
        return self.time * 1000

    def angle_in_degrees(self) -> float:
        return math.degrees(self.angle)

    def angular_speed_in_deg_per_sec(self) -> float:
        return math.degrees(self.angular_speed)

    def max_angle_deg(self) -> float:
        return math.degrees(self.max_angle)

    def torque_x10(self) -> float:
        return self.torque * 10
