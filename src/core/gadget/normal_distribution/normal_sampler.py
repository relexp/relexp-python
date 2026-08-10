"""A thin, unseeded Normal-distribution sampler.

Intentionally left unseeded so sampled values remain stochastic across
runs. ``std_dev=0`` always returns exactly ``mean``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalSampler:
    mean: float
    std_dev: float

    @staticmethod
    def of(mean: float, std_dev: float) -> "NormalSampler":
        return NormalSampler(mean, std_dev)

    def generate_sample(self) -> float:
        return random.gauss(self.mean, self.std_dev)
