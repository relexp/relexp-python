"""Small numeric helpers shared across chapters: ``sigmoid`` (the logistic
function), ``clip`` (clamp a value to ``[min, max]``), and ``discounted_sum``
(a 0-indexed discounted dot product used to build n-step returns).
"""
from __future__ import annotations

import math
from typing import Sequence


def sigmoid(x: float) -> float:
    """The logistic function ``1 / (1 + exp(-x))``."""
    return 1.0 / (1.0 + math.exp(-x))


def clip(value: float, min_value: float, max_value: float) -> float:
    """Clamps ``value`` to ``[min_value, max_value]`` inclusive."""
    lower_than_max = min(value, max_value)
    return max(lower_than_max, min_value)


def discounted_sum(values: Sequence[float], gamma: float) -> float:
    """Discounted dot product ``sum(values[i] * gamma**i for i in range(len(values)))``.

    The first element is weighted by ``gamma**0 == 1`` (unscaled), not by an
    outer ``gamma**1`` factor -- this is a 0-indexed window sum, not a
    return pre-multiplied by an external discount step.
    """
    return sum(value * gamma**i for i, value in enumerate(values))
