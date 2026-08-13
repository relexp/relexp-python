"""Factory functions building zero-argument start-state suppliers.

DEVIATION from a literal translation: Java's ``StartStateSupplier`` is a
3-member enum where ``.of(parkingParameters)`` throws
``IllegalArgumentException`` when called on the ``DEFINED`` member (only
``.ofDefined(...)`` works for it). Python has no method overloading and no
need to cram three construction strategies into one type, so this module
is three plain functions instead -- each only knows how to do the one
thing it's for, so there is no "wrong method on this variant" case left
to throw for.
"""
from __future__ import annotations

import random
from typing import Callable

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters
from src.chapters.ch8.domain.environment.state_parking import StateParking

StartStateSupplier = Callable[[], StateParking]


def of_defined(n_occup: int, fee: FeeEnum) -> StartStateSupplier:
    return lambda: StateParking.of_start(n_occup, fee)


def zero_occup_random_fee(parameters: ParkingParameters) -> StartStateSupplier:
    return lambda: StateParking.of_start(0, FeeEnum.random())


def random_occup_random_fee(parameters: ParkingParameters) -> StartStateSupplier:
    return lambda: StateParking.of_start(random.randint(0, parameters.n_spots), FeeEnum.random())
