"""Tracks the best rollout seen so far during one planning try.
``update`` replaces the best only on a STRICT ``>`` comparison -- ties
keep the FIRST-found rollout, not the latest.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class BestRollout:
    return_best: float
    actions: Optional[List]

    @staticmethod
    def empty() -> "BestRollout":
        return BestRollout(-sys.float_info.max, None)

    @staticmethod
    def of(return_best: float, actions: List) -> "BestRollout":
        return BestRollout(return_best, actions)

    def update(self, rolling_result, actions: List) -> "BestRollout":
        return BestRollout.of(rolling_result.acc_rewards, actions) if rolling_result.acc_rewards > self.return_best else self
