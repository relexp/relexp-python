"""Maps a full ``StatePong`` to the reduced ``StateLongPong`` the long
memory reads/fits. ``delta_x`` is the ABSOLUTE distance between the ball's
predicted landing x and the current paddle x -- always non-negative,
direction-agnostic (the ball could land to either side of the paddle).

The ``(time_hit, delta_x)`` dimension ORDER is preserved exactly
throughout this module and mirrored by ``MemorySettings.get_sigma_time_hit``
/``get_sigma_delta_x`` and the RBF kernel-grid construction in
``LongMemoryRbf`` -- do not swap it, the fitted network's 2 input
dimensions are order-sensitive.
"""
from __future__ import annotations

from typing import List

from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator


def as_input(state_long: StateLongPong) -> List[float]:
    return [state_long.time_hit, state_long.delta_x]


def as_input_arr(state_long: StateLongPong) -> List[float]:
    return [state_long.time_hit, state_long.delta_x]


def state_long(time_hit_calculator: BallHitFloorCalculator, state: StatePong) -> StateLongPong:
    hit_res = time_hit_calculator.calculate(state.copy())
    delta_x = hit_res.x_ball - state.pos_paddle.x
    return StateLongPong.of(hit_res.time_hit, abs(delta_x))
