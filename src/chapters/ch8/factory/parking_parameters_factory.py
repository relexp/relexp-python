"""``for_test()``: small, fast environment parameters for unit tests.
``for_running()``: book-scale parameters (100,000 steps, a car arriving
every step, a higher departure rate).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters


def for_test() -> ParkingParameters:
    return ParkingParameters(
        n_spots=5, fee_charging=2.0, fee_no_charging=1.0,
        prob_arriving=0.2, prob_departing=0.1, prob_charging_request=0.5, max_steps=10)


def for_running() -> ParkingParameters:
    return dataclasses.replace(
        for_test(), n_spots=5, max_steps=100_000, fee_charging=2.0, fee_no_charging=1.0,
        prob_arriving=1.0, prob_departing=0.2)
