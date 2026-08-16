"""The lander's state: position ``y`` and vertical speed ``spd``."""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters


@dataclass(frozen=True)
class StateLunar:
    y: float
    spd: float

    @staticmethod
    def of(y: float, spd: float) -> "StateLunar":
        return StateLunar(y, spd)

    @staticmethod
    def random_pos_and_speed(ep: LunarParameters) -> "StateLunar":
        return StateLunar.of(_rand_y(ep), _rand_spd(ep))

    @staticmethod
    def random_pos_and_zero_speed(ep: LunarParameters) -> "StateLunar":
        return StateLunar.of(_rand_y(ep), 0.0)

    @staticmethod
    def zero_pos_and_speed() -> "StateLunar":
        return StateLunar.of(0.0, 0.0)


def _rand_y(ep: LunarParameters) -> float:
    return random.uniform(ep.y_surface, ep.y_max)


def _rand_spd(ep: LunarParameters) -> float:
    return random.uniform(-ep.spd_max, ep.spd_max)
