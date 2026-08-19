"""Accumulates the state of one planning try: how many rollouts were
attempted, how many failed, the best return/actions found so far, whether
this was the (time-based) second try, and a ``CpuTimer`` started when the
try began.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional

from src.core.gadget.timer.cpu_timer import CpuTimer


@dataclass
class PlanningStatus:
    timer: CpuTimer
    n_rollouts: int
    n_rollouts_failed: int
    return_best: float
    actions: List
    is_second_rollout_try: bool

    @staticmethod
    def empty() -> "PlanningStatus":
        return PlanningStatus(
            timer=CpuTimer.empty(),
            n_rollouts=0,
            n_rollouts_failed=0,
            return_best=0.0,
            actions=[],
            is_second_rollout_try=False,
        )

    def update(self, rolling_result, best_rollout) -> "PlanningStatus":
        return PlanningStatus(
            timer=self.timer,
            n_rollouts=self.n_rollouts + 1,
            n_rollouts_failed=self.n_rollouts_failed + (1 if rolling_result.is_end_fail else 0),
            return_best=best_rollout.return_best,
            actions=best_rollout.actions,
            is_second_rollout_try=False,
        )

    def with_second_rollout_try(self, value: bool) -> "PlanningStatus":
        return dataclasses.replace(self, is_second_rollout_try=value)

    def first_action(self) -> Optional[object]:
        if not self.actions:
            raise ValueError("no actions available")
        return self.actions[0]

    def is_time_exceeded(self, time_max_in_ms: float) -> bool:
        return self.timer.absolute_progress_in_millis() > time_max_in_ms

    def n_rollouts_succeeded(self) -> int:
        return self.n_rollouts - self.n_rollouts_failed

    def is_all_rollouts_failed(self) -> bool:
        return self.n_rollouts_succeeded() == 0

    def is_some_rollouts_success(self) -> bool:
        return self.n_rollouts_succeeded() > 0
