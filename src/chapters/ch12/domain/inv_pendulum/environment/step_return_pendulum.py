"""The result of one pendulum environment step."""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum


@dataclass(frozen=True)
class StepReturnPendulum:
    state_new: StatePendulum
    is_fail: bool
    is_terminal: bool
    reward: float
