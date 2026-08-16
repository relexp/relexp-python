"""Episode start-state suppliers.

``StartStateSupplierRandomAndClipped`` draws a state uniformly over the
FULL ``[y_surface, y_max]``/``[-spd_max, spd_max]`` range and only then
clips each dimension independently to the configured ``(min, max)`` --
draw-then-clip, not clip-then-draw. This matters for degenerate ranges
(e.g. training's y range is the single point ``(y_max, y_max)``): the
random y draw is always discarded and clipped to exactly ``y_max``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.core.util.math_util import clip


@dataclass(frozen=True)
class StartStateSupplierRandomAndClipped:
    ep: LunarParameters
    y_min_max: tuple[float, float]
    spd_min_max: tuple[float, float]

    @staticmethod
    def create(
            ep: LunarParameters, y_min_max: tuple[float, float], spd_min_max: tuple[float, float],
    ) -> "StartStateSupplierRandomAndClipped":
        return StartStateSupplierRandomAndClipped(ep, y_min_max, spd_min_max)

    def get_start_state(self) -> StateLunar:
        state = StateLunar.random_pos_and_speed(self.ep)
        y_clipped = clip(state.y, self.y_min_max[0], self.y_min_max[1])
        spd_clipped = clip(state.spd, self.spd_min_max[0], self.spd_min_max[1])
        return StateLunar.of(y_clipped, spd_clipped)


@dataclass(frozen=True)
class StartStateSupplierRandomHeightZeroSpeed:
    ep: LunarParameters

    @staticmethod
    def create(ep: LunarParameters) -> "StartStateSupplierRandomHeightZeroSpeed":
        return StartStateSupplierRandomHeightZeroSpeed(ep)

    def get_start_state(self) -> StateLunar:
        return StateLunar.random_pos_and_zero_speed(self.ep)
