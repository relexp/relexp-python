"""Settings controlling one ``Planner.plan`` call: the fixed rollout-count
budget for the first try, the wall-clock time budget for the fallback
second try (used only if every first-try rollout failed), the rollout
sequence length, and the probability of switching actions mid-sequence.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class PlanningSettings:
    max_time_in_ms: int
    min_nof_iterations: int
    max_depth: int
    prob_action_change: float

    def with_max_depth(self, max_depth: int) -> "PlanningSettings":
        return dataclasses.replace(self, max_depth=max_depth)
