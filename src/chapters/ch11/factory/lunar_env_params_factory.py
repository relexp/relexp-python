"""Default physical/reward parameters for the Lunar Lander environment."""
from __future__ import annotations

from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters


def produce_default() -> LunarParameters:
    return LunarParameters(
        mass_lander=500.0,
        dt=0.2,
        g=1.62,
        force_min=0.0,
        force_max=2.0,
        y_surface=0.0,
        y_max=5.0,
        spd_max=5.0,
        spd_limit_crash=1.0,
        reward_fail=-100.0,
        reward_success=100.0,
        reward_step=-1.0,
    )
