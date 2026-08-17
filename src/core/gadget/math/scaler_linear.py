"""Affine map ``out = m*in + b`` solved from a domain interval
``[d0, d1]`` mapped to a range interval ``[r0, r1]``, with ``calc_in`` as
the inverse of ``calc_out``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScalerLinear:
    m: float
    b: float

    @staticmethod
    def of(d0: float, d1: float, r0: float, r1: float) -> "ScalerLinear":
        m = (r1 - r0) / (d1 - d0)
        b = r0 - m * d0
        return ScalerLinear(m=m, b=b)

    def calc_out(self, x: float) -> float:
        return self.m * x + self.b

    def calc_in(self, y: float) -> float:
        return (y - self.b) / self.m
