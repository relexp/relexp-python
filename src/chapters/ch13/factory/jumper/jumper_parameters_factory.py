"""Shipped jumper scenario parameters: 3 max height/position, a coin worth
1.0 sitting on cells (1,1), (2,2), (3,3) -- the "climb one height unit per
x unit" diagonal -- and a -10 fail penalty.
"""
from __future__ import annotations

from src.chapters.ch13.implem.jumper.jumper_parameters import JumperParameters
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper

POS_WITH_COINS = [StateJumper.of(1, 1), StateJumper.of(2, 2), StateJumper.of(3, 3)]


def produce() -> JumperParameters:
    return JumperParameters(
        max_height=3,
        max_pos=3,
        reward_coin=1.0,
        reward_not_coin=0.0,
        reward_fail=-10.0,
        pos_with_coins=POS_WITH_COINS,
    )
