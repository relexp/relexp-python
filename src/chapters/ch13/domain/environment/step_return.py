"""The outcome of one environment step: the new state, whether the episode
ended (terminally or by failure), and the single-step reward.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

S = TypeVar("S")


@dataclass(frozen=True)
class StepReturn(Generic[S]):
    state_new: S
    is_terminal: bool
    is_fail: bool
    reward: float
