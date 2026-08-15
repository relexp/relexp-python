"""Initialization/clipping parameters for the cannon agent's Gaussian
policy: init/min/max ``(mean, std)`` plus gradient-clip bounds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gadget.math.mean_and_std_memory_parameters import MeanAndStdMemoryParameters


@dataclass(frozen=True)
class AgentParametersCannon:
    mean_and_std_init: MeanAndStd
    mean_and_std_min: MeanAndStd
    mean_and_std_max: MeanAndStd
    gradz_mean_max: float
    gradz_std_max: float

    def min_z_std(self) -> float:
        return self._log(self.mean_and_std_min.std)

    def max_z_std(self) -> float:
        return self._log(self.mean_and_std_max.std)

    def z_init(self) -> MeanAndStdMemoryParameters:
        return MeanAndStdMemoryParameters.of(
            self.mean_and_std_init.mean, self._log(self.mean_and_std_init.std))

    @staticmethod
    def _log(std: float) -> float:
        # Matches Java's Math.log semantics (std==0.0 -> -Infinity rather
        # than raising) since MeanAndStd.of only guarantees std >= 0, and
        # a std of exactly 0.0 is a legitimate (if degenerate) clip bound.
        if std <= 0.0:
            return -math.inf
        return math.log(std)
