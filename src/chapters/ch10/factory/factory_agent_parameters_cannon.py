"""Preset cannon agent parameters with different clipping/gradient-clip
settings.

Java's ``Double.MIN_VALUE`` (the smallest positive SUBNORMAL double,
~4.9e-324 -- NOT ``sys.float_info.min``, the smallest *normal* double,
~2.2e-308) is used as an effectively-just-above-zero std lower bound, so
its Python translation is the literal ``5e-324`` (the same smallest
positive float64 subnormal), keeping ``log(min_std)`` a large-but-finite
negative number rather than ``-inf``. Java's ``Double.MAX_VALUE`` matches
``sys.float_info.max`` exactly.
"""
from __future__ import annotations

import math
import sys

from src.chapters.ch10.cannon.domain.agent.agent_parameters_cannon import AgentParametersCannon
from src.core.gadget.math.mean_and_std import MeanAndStd

ANGLE_MAX_RAD = math.radians(45)
INIT_ANGLE_MEAN = math.pi / 16  # ~11 degrees
INIT_ANGLE_STD = math.pi / 16  # ~11 degrees
GRADZ_MEAN_MAX = 1e-3
GRADZ_STD_MAX = 1e-3

_DOUBLE_MIN_VALUE = 5e-324  # smallest positive float64 subnormal, matches Java's Double.MIN_VALUE
_DOUBLE_MAX_VALUE = sys.float_info.max  # matches Java's Double.MAX_VALUE


def no_clipping(mean: float, std: float) -> AgentParametersCannon:
    return AgentParametersCannon(
        mean_and_std_init=MeanAndStd.of(mean, std),
        mean_and_std_min=MeanAndStd.of(-_DOUBLE_MAX_VALUE, _DOUBLE_MIN_VALUE),
        mean_and_std_max=MeanAndStd.of(_DOUBLE_MAX_VALUE, _DOUBLE_MAX_VALUE),
        gradz_mean_max=_DOUBLE_MAX_VALUE,
        gradz_std_max=_DOUBLE_MAX_VALUE,
    )


def clip_in_0_and_45_degrees(mean: float, std: float) -> AgentParametersCannon:
    return AgentParametersCannon(
        mean_and_std_init=MeanAndStd.of(mean, std),
        mean_and_std_min=MeanAndStd.of(0.0, _DOUBLE_MIN_VALUE),
        mean_and_std_max=MeanAndStd.of(ANGLE_MAX_RAD, _DOUBLE_MAX_VALUE),
        gradz_mean_max=_DOUBLE_MAX_VALUE,
        gradz_std_max=_DOUBLE_MAX_VALUE,
    )


def clip_in_0_and_45_degrees_and_gradient(mean: float, std: float) -> AgentParametersCannon:
    p = clip_in_0_and_45_degrees(mean, std)
    return AgentParametersCannon(
        mean_and_std_init=p.mean_and_std_init,
        mean_and_std_min=p.mean_and_std_min,
        mean_and_std_max=p.mean_and_std_max,
        gradz_mean_max=GRADZ_MEAN_MAX,
        gradz_std_max=GRADZ_STD_MAX,
    )


def for_running() -> AgentParametersCannon:
    return clip_in_0_and_45_degrees_and_gradient(INIT_ANGLE_MEAN, INIT_ANGLE_STD)


def for_running_no_mean_clipping() -> AgentParametersCannon:
    return clip_in_0_and_45_degrees(INIT_ANGLE_MEAN, INIT_ANGLE_STD)


def animation() -> AgentParametersCannon:
    return clip_in_0_and_45_degrees_and_gradient(INIT_ANGLE_MEAN, INIT_ANGLE_STD / 2)
