"""A "bag of optional-shaped" per-episode training progress summary.

Every field is ``Optional[...] = None``, since a given chapter only
populates a subset (chapter 4 sets ``sum_rewards``/``n_steps``/``td_error``/
``td_best_action``; the rest are for later chapters).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ProgressMeasures:
    sum_rewards: Optional[float] = None
    n_steps: Optional[int] = None
    td_error: Optional[float] = None
    td_best_action: Optional[float] = None
    td_error_clipped: Optional[float] = None
    grad_mean: Optional[float] = None
    grad_mean_clipped: Optional[float] = None
    std_actor: Optional[float] = None
    n_memory: Optional[int] = None
