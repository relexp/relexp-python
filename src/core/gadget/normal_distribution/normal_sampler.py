"""A thin, genuinely-random (unseeded) Normal-distribution sampler.

Java reference: core.foundation.gadget.normal_distribution.NormalSampler
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\normal_distribution\\NormalSampler.java)

Used by the Road scenario's ``InformerRoadParams.rewardAtTerminalPos`` to
sample a (possibly stochastic) fail reward from ``Normal(mean, std)`` on
every call (ch4-analysis.md section 4/6). A dedicated class is not
strictly required in Python (a one-line ``random.gauss(mean, std)`` call
would suffice) but is kept for structural parity with the Java reference.
Intentionally left unseeded, matching Java's ``new Random()`` -- the
Road scenario's stochastic-fail-reward variant exists specifically to
demonstrate reward randomness, so it must not be made deterministic here.
``std=0`` degenerates to always returning exactly ``mean``, matching
Java's ``Random.nextGaussian()`` behavior (no special-casing needed).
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
