"""Small numeric helpers shared across chapters: ``sigmoid`` (the logistic
function) and ``clip`` (clamp a value to ``[min, max]``).
"""
from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    """The logistic function ``1 / (1 + exp(-x))``."""
    return 1.0 / (1.0 + math.exp(-x))


def clip(value: float, min_value: float, max_value: float) -> float:
    """Clamps ``value`` to ``[min_value, max_value]`` inclusive."""
    lower_than_max = min(value, max_value)
    return max(lower_than_max, min_value)
