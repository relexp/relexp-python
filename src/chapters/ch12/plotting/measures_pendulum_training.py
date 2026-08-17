"""One per-episode snapshot of the pendulum trainer's observable
quantities -- the source data for the training-progress plots.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasuresPendulumTraining:
    episode: float
    sum_rewards: float
    loss: float
    q0ccw: float
    q0n: float
    q0cw: float
    time: float
    n_steps: float
