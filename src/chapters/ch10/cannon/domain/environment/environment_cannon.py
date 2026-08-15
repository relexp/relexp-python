"""Deterministic ballistic-range environment with a quadratic
wind-resistance correction:

    d = (1 - kp*v0^2) * v0^2 * sin(2*angle) / g
    reward = -abs(d - target_distance)

No randomness at all (unlike the bandit environment): given the same
action, ``step`` always returns the same result. Package spelling is
"environment", correcting the Java source's "envrionment" typo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.environment.environment_parameters_cannon import (
    EnvironmentParametersCannon,
)
from src.chapters.ch10.cannon.domain.environment.step_return_cannon import StepReturnCannon


@dataclass
class EnvironmentCannon:
    parameters: EnvironmentParametersCannon

    @staticmethod
    def of(parameters: EnvironmentParametersCannon) -> "EnvironmentCannon":
        return EnvironmentCannon(parameters)

    def step(self, action: float) -> StepReturnCannon:
        p = self.parameters
        psi = action
        v0_sqr = p.speed_init ** 2
        d = (1 - p.wind_resistance_coefficient * v0_sqr) * v0_sqr * math.sin(2 * psi) / p.constant_of_gravity
        reward = -abs(d - p.distance_target)
        return StepReturnCannon(reward=reward, distance=d, angle=psi)
