"""Fixed configuration for the jumper scenario: the reward/penalty amounts
and the set of coin-carrying ``(height, x_pos)`` cells.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch13.implem.jumper.state_jumper import StateJumper


@dataclass(frozen=True)
class JumperParameters:
    max_height: int
    max_pos: int
    reward_coin: float
    reward_not_coin: float
    reward_fail: float
    pos_with_coins: list[StateJumper] = field(default_factory=list)
