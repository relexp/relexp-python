"""Physical/reward parameters for the 1-D Lunar Lander environment.

``y_max``/``spd_max`` double as the memory boundary used to build the
actor/critic RBF kernel grids (``y_space``/``spd_space``), not just
physics limits.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.util.math_util import clip

TOL = 1e-3


@dataclass(frozen=True)
class LunarParameters:
    mass_lander: float  # kg
    dt: float  # seconds
    g: float  # gravitational constant at the moon
    force_min: float  # minimum force applicable to the lander, in kN
    force_max: float  # maximum force applicable to the lander, in kN
    y_surface: float  # minimum height of the lunar surface, in meters
    y_max: float  # maximum height of the lander, in meters
    spd_max: float  # maximum absolute speed of the lander, in m/s
    spd_limit_crash: float  # speed limit for a crash landing, in m/s
    reward_fail: float
    reward_success: float
    reward_step: float

    def y_space(self, n_items: int) -> list[float]:
        return _linspace(self.y_surface, self.y_max + TOL, n_items)

    def spd_space(self, n_items: int) -> list[float]:
        return _linspace(-self.spd_max, self.spd_max + TOL, n_items)

    def clipped_force(self, force: float) -> float:
        return clip(force, self.force_min, self.force_max)


def _linspace(start: float, end: float, n: int) -> list[float]:
    if n == 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]
