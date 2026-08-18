"""Lane-change rollout policies: ``uniform_random`` (uniform over the 3
actions, Java's plain ``random`` policy -- named ``uniform_random`` here to
avoid shadowing the stdlib ``random`` module) and ``zero_or_random`` (80%
chance of ``ZERO``, otherwise falls back to ``uniform_random`` -- roughly
86.7% ``ZERO`` overall). ``zero_or_random`` is the ONLY one actually wired
into any lane_change dependency/runner; it materially biases the
simulation phase toward "go straight" and must not be replaced with a
uniform rollout.
"""
from __future__ import annotations

import random

from src.chapters.ch13.implem.lane_change.action_lane import ActionLane
from src.chapters.ch13.implem.lane_change.state_lane import StateLane

PROB_ZERO = 0.8


def uniform_random(state: StateLane) -> ActionLane:
    actions = ActionLane.actions()
    return actions[random.randrange(len(actions))]


def zero_or_random(state: StateLane) -> ActionLane:
    return ActionLane.ZERO if random.random() < PROB_ZERO else uniform_random(state)
