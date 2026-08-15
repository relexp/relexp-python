"""Numerically-stable softmax over a sequence of values.

Subtracts the maximum input before exponentiating so large, same-scale
inputs (e.g. ~800) stay finite instead of overflowing to ``inf``/``nan``,
while producing the exact same normalized result as the naive formula.
"""
from __future__ import annotations

import math
from typing import Sequence


def softmax(values: Sequence[float]) -> list[float]:
    max_value = max(values)
    exponentials = [math.exp(v - max_value) for v in values]
    total = sum(exponentials)
    return [e / total for e in exponentials]
