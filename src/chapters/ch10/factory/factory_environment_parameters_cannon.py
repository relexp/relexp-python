"""Default physical parameters for the cannon environment."""
from __future__ import annotations

from src.chapters.ch10.cannon.domain.environment.environment_parameters_cannon import (
    EnvironmentParametersCannon,
)


def create_default() -> EnvironmentParametersCannon:
    return EnvironmentParametersCannon(
        wind_resistance_coefficient=1e-5,
        speed_init=300.0,
        constant_of_gravity=9.81,
        distance_target=800,
    )
