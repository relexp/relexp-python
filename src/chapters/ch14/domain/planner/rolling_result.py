"""The per-rollout summary produced by ``ActionSequenceRoller.roll`` and
consumed by ``BestRollout``/``PlanningStatus``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RollingResult:
    acc_rewards: float
    is_end_terminal: bool
    is_end_fail: bool
    n_steps: int
