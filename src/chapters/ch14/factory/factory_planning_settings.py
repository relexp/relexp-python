"""Shipped ``PlanningSettings`` presets. ``for_running()`` gets a much
shorter fallback time budget (10ms vs 100ms) and a shallower base depth
(10 vs 15) than ``for_test()``. ``for_executor`` is always derived from
``for_test()`` (100ms budget), only ``max_depth`` overridden -- it is NOT
derived from ``for_running()``.
"""
from __future__ import annotations

from src.chapters.ch14.domain.settings.planning_settings import PlanningSettings


def for_test() -> PlanningSettings:
    return PlanningSettings(max_time_in_ms=100, min_nof_iterations=100, max_depth=15, prob_action_change=0.3)


def for_running() -> PlanningSettings:
    return PlanningSettings(max_time_in_ms=10, min_nof_iterations=100, max_depth=10, prob_action_change=0.3)


def for_executor(max_depth: int) -> PlanningSettings:
    return for_test().with_max_depth(max_depth)
