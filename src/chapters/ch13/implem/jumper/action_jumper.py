"""The two jumper actions: climb (``UP``, height delta +1) or stay
(``N``, height delta 0).
"""
from __future__ import annotations

from enum import Enum


class ActionJumper(Enum):
    UP = 1
    N = 0

    @property
    def delta(self) -> int:
        return self.value

    @staticmethod
    def actions() -> list["ActionJumper"]:
        return list(ActionJumper)
