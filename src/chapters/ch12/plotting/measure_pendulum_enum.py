"""Which ``MeasuresPendulumTraining`` field a plot/test reads, with its
axis description.
"""
from __future__ import annotations

from enum import Enum


class MeasurePendulumEnum(Enum):
    EPISODE = ("Episode", lambda m: m.episode)
    RETURN = ("Return", lambda m: m.sum_rewards)
    LOSS = ("Loss", lambda m: m.loss)
    Q0CCW = ("Q0ccw", lambda m: m.q0ccw)
    Q0N = ("Q0n", lambda m: m.q0n)
    Q0CW = ("Q0cw", lambda m: m.q0cw)
    TIME = ("Time", lambda m: m.time)
    N_STEPS = ("Nof. steps", lambda m: m.n_steps)

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
