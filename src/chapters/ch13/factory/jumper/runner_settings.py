"""A named (uct_exploration, discount_defensive, learning_rate_defensive)
preset, used to bundle the exploration/backup knobs
``runner_searcher_jumper`` picks from.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunnerSettings:
    uct_exploration: float
    discount_defensive: float
    learning_rate_defensive: float
