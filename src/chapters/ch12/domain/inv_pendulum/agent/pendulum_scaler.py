"""Normalizes raw (angle, angular speed) state values into the neural
network's input range -- Q-value OUTPUTS are never scaled (see
``agent_pendulum.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.agent.agent_parameters_pendulum import AgentParameters
from src.core.gadget.math.scaler_linear import ScalerLinear


@dataclass(frozen=True)
class PendulumScaler:
    scaler_angle: ScalerLinear
    scaler_angular_speed: ScalerLinear

    @staticmethod
    def of(p: AgentParameters) -> "PendulumScaler":
        return PendulumScaler(
            ScalerLinear.of(-p.angle_max_magnitude, p.angle_max_magnitude, p.net_in_min, p.net_in_max),
            ScalerLinear.of(-p.angular_speed_max_magnitude, p.angular_speed_max_magnitude,
                             p.net_in_min, p.net_in_max),
        )

    def normalise_angle(self, angle: float) -> float:
        return self.scaler_angle.calc_out(angle)

    def normalise_angular_speed(self, angular_speed: float) -> float:
        return self.scaler_angular_speed.calc_out(angular_speed)
