"""A (z_mean, z_std) memory-parameter pair for a log-std-parameterized
Gaussian policy: ``z_std`` is ``log(std)``, not ``std`` itself, so unlike
``MeanAndStd`` it is legitimately negative whenever ``std < 1`` and is not
validated to be non-negative.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeanAndStdMemoryParameters:
    z_mean: float
    z_std: float

    @staticmethod
    def of(z_mean: float, z_std: float) -> "MeanAndStdMemoryParameters":
        return MeanAndStdMemoryParameters(z_mean, z_std)
