"""Episode-start-state suppliers for the inverted pendulum.

KNOWN JAVA BUG, reproduced literally (see claude/translation/ch12-analysis.md
## 10). ``RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`` and ``RANDOM_FEASIBLE_ANGLE_AND_SPEED``
match Java's exact (asymmetric) expression ``doubleInInterval(-x*K, x) * K``
-- the upper bound passed into the uniform draw is NOT itself scaled by
``K``, only the lower bound and the final result are -- instead of the
evidently-intended symmetric ``[-x*K, x*K]`` range. Do not "fix" this.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum

EXCEPTION_MESSAGE = "Wrong method used in StartStateSupplierEnum, use create/of instead"
ANGLE_CAN_RECOVER = 0.01
K_ANGLE = 0.1
K_SPD = 0.2


@dataclass(frozen=True)
class _StartStateSupplier:
    get_start_state: Callable[[], StatePendulum]


class StartStateSupplierEnum(Enum):
    ZERO_ANGLE_ZERO_SPEED = "ZERO_ANGLE_ZERO_SPEED"
    SMALL_ANGLE_ZERO_SPEED = "SMALL_ANGLE_ZERO_SPEED"
    GIVEN_ANGLE_ZERO_SPEED = "GIVEN_ANGLE_ZERO_SPEED"
    RANDOM_SMALL_ANGLE_ZERO_SPEED = "RANDOM_SMALL_ANGLE_ZERO_SPEED"
    RANDOM_FEASIBLE_ANGLE_ZERO_SPEED = "RANDOM_FEASIBLE_ANGLE_ZERO_SPEED"
    RANDOM_FEASIBLE_ANGLE_AND_SPEED = "RANDOM_FEASIBLE_ANGLE_AND_SPEED"

    def create(self) -> _StartStateSupplier:
        if self is StartStateSupplierEnum.ZERO_ANGLE_ZERO_SPEED:
            return _StartStateSupplier(lambda: StatePendulum.of_start(0.0, 0.0))
        if self is StartStateSupplierEnum.SMALL_ANGLE_ZERO_SPEED:
            return _StartStateSupplier(lambda: StatePendulum.of_start(ANGLE_CAN_RECOVER, 0.0))
        if self is StartStateSupplierEnum.RANDOM_SMALL_ANGLE_ZERO_SPEED:
            return _StartStateSupplier(
                lambda: StatePendulum.of_start(random.uniform(-ANGLE_CAN_RECOVER, ANGLE_CAN_RECOVER), 0.0))
        raise ValueError(EXCEPTION_MESSAGE)

    def of_start_angle(self, angle: float) -> _StartStateSupplier:
        return _StartStateSupplier(lambda: StatePendulum.of_start(angle, 0.0))

    def of(self, pp: PendulumParameters) -> _StartStateSupplier:
        if self is StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_ZERO_SPEED:
            # KNOWN JAVA BUG, reproduced literally -- see module docstring.
            def get_start_state() -> StatePendulum:
                angle = random.uniform(-pp.angle_max * K_ANGLE, pp.angle_max) * K_ANGLE
                return StatePendulum.of_start(angle, 0.0)

            return _StartStateSupplier(get_start_state)
        if self is StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED:
            def get_start_state() -> StatePendulum:
                angle = random.uniform(-pp.angle_max * K_ANGLE, pp.angle_max * K_ANGLE)
                # KNOWN JAVA BUG, reproduced literally (speed dimension only) -- see module docstring.
                speed = random.uniform(-pp.angle_speed_max * K_SPD, pp.angle_speed_max) * K_SPD
                return StatePendulum.of_start(angle, speed)

            return _StartStateSupplier(get_start_state)
        raise ValueError(EXCEPTION_MESSAGE)
