"""Element-wise discounting and suffix-sum helpers for reward lists.

``discounted_elements`` indexes from position 0 of whatever list is passed
in, so callers control what "position 0" means (e.g. the start of a whole
path vs. a sub-slice) -- this is what lets ``get_returns`` compute either an
absolute-index or a position-relative return depending on what slice was
discounted before calling it.
"""
from __future__ import annotations

from typing import Sequence


def discounted_elements(rewards: Sequence[float], discount: float) -> list[float]:
    """Element-wise ``rewards[i] * discount**i``, 0-indexed from the start
    of ``rewards``."""
    return [reward * discount**i for i, reward in enumerate(rewards)]


def get_returns(discounted_rewards: Sequence[float]) -> list[float]:
    """Reverse/suffix cumulative sum: ``returns[i] = sum(discounted_rewards[i:])``."""
    returns: list[float] = []
    running_sum = 0.0
    for value in reversed(discounted_rewards):
        running_sum += value
        returns.append(running_sum)
    returns.reverse()
    return returns
