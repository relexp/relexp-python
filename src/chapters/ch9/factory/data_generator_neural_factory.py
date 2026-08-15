"""Generates ``y = x`` training data for the neural-network demo: no
noise, a trivial identity target, x linearly spaced over
``[lower, upper]``.
"""
from __future__ import annotations


def generate_data(n_samples: int, lower: float, upper: float) -> tuple[list[float], list[float]]:
    if n_samples == 1:
        xs = [float(lower)]
    else:
        step = (upper - lower) / (n_samples - 1)
        xs = [lower + i * step for i in range(n_samples)]
    ys = list(xs)
    return xs, ys
