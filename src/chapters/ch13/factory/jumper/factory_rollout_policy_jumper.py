"""Jumper's rollout policy: genuinely uniform-random over its 2 actions
(unlike lane_change's heavily-biased ``zero_or_random``).
"""
from __future__ import annotations

import random

from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper


def rollout_policy(state: StateJumper) -> ActionJumper:
    actions = ActionJumper.actions()
    return actions[random.randrange(len(actions))]
