"""Physical/reward parameters of the inverted pendulum environment.

``reward_step`` is carried for structural parity with Java but is never
referenced by the reward formula anywhere in this chapter (every factory
sets it to 0) -- a dead parameter in both languages.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PendulumParameters:
    inertia: float  # rod inertia (kg/m2)
    length: float  # rod length (m)
    m: float  # rod mass (kg)
    dt: float  # time step (s)
    g: float  # gravitational constant (m/s2)
    reward_fail: float
    reward_step: float  # dead parameter, never read (see module docstring)
    angle_max: float  # magnitude of maximum allowed angle (rad)
    angle_speed_max: float  # magnitude of assumed maximum angular speed (rad/s)
    lambda_en_loss: float  # weight for the energy-loss reward term
    lambda_fail: float  # weight for the fail-penalty reward term
    max_time: float  # maximum episode time (s)

    def max_steps(self) -> int:
        return int(self.max_time / self.dt)

    def theta_space(self, n_items: int) -> list[float]:
        return list(np.linspace(-self.angle_max, self.angle_max, n_items))

    def theta_space_in_degrees(self, n_items: int) -> list[float]:
        return [math.degrees(v) for v in self.theta_space(n_items)]

    def narrow_spd_space(self, n_items: int) -> list[float]:
        narrow = self._narrow_spd()
        return list(np.linspace(-narrow, narrow, n_items))

    def narrow_spd_space_in_deg_per_sec(self, n_items: int) -> list[float]:
        return [math.degrees(v) for v in self.narrow_spd_space(n_items)]

    def _narrow_spd(self) -> float:
        return self.angle_speed_max / 4
