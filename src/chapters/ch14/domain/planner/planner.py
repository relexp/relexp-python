"""The core two-phase rollout-planning loop: generate random action
sequences, roll each out, and keep the best. First try runs until
``min_nof_iterations`` rollouts have been attempted (a fixed ROLLOUT-COUNT
budget, regardless of how long that takes). If EVERY rollout in that first
try failed, a second try runs until a WALL-CLOCK TIME budget
(``max_time_in_ms``) is exceeded, hoping to find any non-failing rollout.
"""
from __future__ import annotations

from typing import Callable

from src.chapters.ch14.domain.planner.best_rollout import BestRollout
from src.chapters.ch14.domain.planner.planning_status import PlanningStatus


class Planner:
    def __init__(self, action_selector, roller, settings):
        self.action_selector = action_selector
        self.roller = roller
        self.settings = settings

    @staticmethod
    def create(action_selector, roller, settings) -> "Planner":
        return Planner(action_selector, roller, settings)

    def plan(self, state_supplier: Callable[[], object], memory) -> PlanningStatus:
        status = self._do_planning_try(state_supplier, memory, self._is_first_try_done)
        if status.is_all_rollouts_failed():
            status = self._do_planning_try(state_supplier, memory, self._is_second_try_done)
            status = status.with_second_rollout_try(True)
        return status

    def _is_first_try_done(self, status: PlanningStatus) -> bool:
        return status.n_rollouts >= self.settings.min_nof_iterations

    def _is_second_try_done(self, status: PlanningStatus) -> bool:
        return status.is_time_exceeded(self.settings.max_time_in_ms)

    def _do_planning_try(self, state_provider, memory, predicate) -> PlanningStatus:
        status = PlanningStatus.empty()
        best_rollout = BestRollout.empty()
        while not predicate(status):
            actions = self.action_selector.select_actions(self.settings.max_depth)
            rolling_result = self.roller.roll(state_provider(), actions, memory)
            best_rollout = best_rollout.update(rolling_result, actions)
            status = status.update(rolling_result, best_rollout)
        return status
