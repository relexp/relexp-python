"""Physical parameters of the cannon environment's ballistic-range
formula (wind-resistance coefficient, initial speed, gravity, target
distance).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentParametersCannon:
    wind_resistance_coefficient: float  # unit-less
    speed_init: float  # m/s
    constant_of_gravity: float  # m/s^2
    distance_target: float  # m
