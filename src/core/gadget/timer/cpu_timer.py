"""A simple wall-clock timer used to bound real-time budgets (e.g. a
planner's retry loop). Built on ``time.perf_counter()`` (monotonic,
unaffected by wall-clock adjustments) rather than ``time.time()``.

``is_time_exceeded()`` compares elapsed time against the BUDGET supplied
at construction (``time_budget_millis``), not against any externally
passed argument -- callers that need to check elapsed time against a
budget decided elsewhere should read ``absolute_progress_in_millis()``
directly instead.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field


@dataclass
class CpuTimer:
    time_budget_millis: float = sys.maxsize
    _start_time: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    @staticmethod
    def new_with_time_budget_in_milli_sec(time_budget_millis: float) -> "CpuTimer":
        return CpuTimer(time_budget_millis)

    @staticmethod
    def empty() -> "CpuTimer":
        return CpuTimer()

    def reset(self) -> None:
        self._start_time = time.perf_counter()

    def is_time_exceeded(self) -> bool:
        return self.absolute_progress_in_millis() > self.time_budget_millis

    def relative_progress(self) -> float:
        return self.absolute_progress_in_millis() / float(self.time_budget_millis)

    def absolute_progress_in_millis(self) -> float:
        return (time.perf_counter() - self._start_time) * 1000.0

    def time_in_minutes_as_string(self) -> str:
        time_in_min = self.absolute_progress_in_millis() / 1000.0 / 60.0
        return f"Time (minutes) = {time_in_min}"

    def time_in_seconds_as_string(self) -> str:
        time_in_sec = self.absolute_progress_in_millis() / 1000.0
        return str(time_in_sec)

    def __str__(self) -> str:
        return (
            f"elapsed time in millis() = {self.absolute_progress_in_millis()}, "
            f"relativeProgress = {self.relative_progress()}"
        )
