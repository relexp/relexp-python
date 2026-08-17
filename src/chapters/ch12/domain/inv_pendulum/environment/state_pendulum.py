"""The inverted pendulum's state: angle (rad), angular speed (rad/s), and
the number of steps taken so far in the current episode.
"""
from __future__ import annotations

from dataclasses import dataclass

IDX_ANGLE = 0
IDX_SPD = 1


@dataclass(frozen=True)
class StatePendulum:
    angle: float
    angular_speed: float
    n_steps: int

    @staticmethod
    def of_start(angle: float, angular_speed: float) -> "StatePendulum":
        return StatePendulum.of(angle, angular_speed, 0)

    @staticmethod
    def of(angle: float, angular_speed: float, n_steps: int) -> "StatePendulum":
        return StatePendulum(angle, angular_speed, n_steps)

    def as_list(self) -> list[float]:
        return [self.angle, self.angular_speed]

    @staticmethod
    def get_state_pendulum_list(list_of_lists: list[list[float]]) -> list["StatePendulum"]:
        return [StatePendulum.of_start(row[IDX_ANGLE], row[IDX_SPD]) for row in list_of_lists]

    def __str__(self) -> str:
        return f"State{{angle={self.angle:.3f}, angularSpeed={self.angular_speed:.3f}}}"
