"""Per-episode/trial accumulator: a running reward sum plus a running step
count, both advanced together by ``add_reward``. A plain float field
replaces Java's separate ``Accumulator`` wrapper class (which has no
behavior beyond "a mutable float" -- a Java-only necessity since
primitives aren't mutable by reference; Python doesn't need it, per
ch14-conversion-notes.md's core-converter recommendation).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MeasuresCombLP:
    reward_sum: float = 0.0
    step_count: int = 0

    @staticmethod
    def empty() -> "MeasuresCombLP":
        return MeasuresCombLP(0.0, 0)

    def add_reward(self, reward: float) -> None:
        self.reward_sum += reward
        self.step_count += 1

    def size(self) -> int:
        return self.step_count

    def sum_rewards(self) -> float:
        return self.reward_sum

    def count(self) -> int:
        return self.step_count

    def count_as_double(self) -> float:
        return float(self.step_count)
