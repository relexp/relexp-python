"""One training-iteration snapshot for the neural regression demo: the
MSE loss and the network's prediction at x=1 and x=10. ``value_left``/
``value_right`` name the evaluation points (x=1 vs. x=10), not a
left/right pair around some center.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasuresOneDimRegressionNeural:
    error: float
    value_left: float
    value_right: float
