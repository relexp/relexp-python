"""The outcome of one environment step: the new state, whether it was
terminal/a failure, and the reward earned. ``is_terminal`` and ``is_fail``
happen to always be equal in this chapter's Pong environment (episodes end
only on a miss), but both fields are kept for structural parity with the
chapter's other environments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

S = TypeVar("S")


@dataclass(frozen=True)
class StepReturn(Generic[S]):
    state_new: Optional[S]
    is_terminal: bool
    is_fail: bool
    reward: float

    @staticmethod
    def empty() -> "StepReturn":
        return StepReturn(state_new=None, is_terminal=False, is_fail=False, reward=0.0)
