"""Builds the ``(deltaX, timeHit)`` grid of long-memory reads used by the
fitted-memory heat map. ``data[time_hit_index][delta_x_index]`` -- ROW
index = timeHit, COLUMN index = deltaX -- matching the heat map's
x-axis="deltaX"/y-axis="timeHit (s)" layout; do not transpose this.
"""
from __future__ import annotations

from typing import List

from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong


def get_grid_data(memory, length: int, settings: PongSettings) -> List[List[float]]:
    x_data = get_x_data(length, settings)
    y_data = get_y_data(length, settings)
    return [
        [memory.read(StateLongPong.of(time_hit, delta_x)) for delta_x in x_data]
        for time_hit in y_data
    ]


def get_x_data(length: int, settings: PongSettings) -> List[float]:
    return _linspace(0.0, settings.x_max(), length)


def get_y_data(length: int, settings: PongSettings) -> List[float]:
    return _linspace(0.0, settings.time_max_hit_bottom(), length)


def _linspace(start: float, end: float, n: int) -> List[float]:
    if n <= 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + step * i for i in range(n)]
