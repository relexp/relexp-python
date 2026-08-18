"""Shipped lane-change scenario parameters: 2.5 m wheelbase, 20 m/s speed,
3 s episode budget, target lane at y=-3 (0.5 m margin), ditch at y=-5.
"""
from __future__ import annotations

from src.chapters.ch13.implem.lane_change.lane_change_parameters import LaneChangeParameters


def produce() -> LaneChangeParameters:
    return LaneChangeParameters(
        wheel_base=2.5,
        speed=20.0,
        time_max=3.0,
        y_pos_desired=-3.0,
        y_pos_desired_margin=0.5,
        y_pos_ditch=-5.0,
        r_fail=-10.0,
        r_change_steering=-1.0,
        r_correct_y_pos=1.0,
        time_step=0.25,
    )
