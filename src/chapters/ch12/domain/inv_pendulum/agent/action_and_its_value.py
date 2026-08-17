"""Pairs an action with a Q-value -- used both for read-out (agent memory
predictions) and for training targets (``TargetCalculator``).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum


@dataclass(frozen=True)
class ActionAndItsValue:
    action: ActionPendulum
    action_value: float

    @staticmethod
    def of(action: ActionPendulum, action_value: float) -> "ActionAndItsValue":
        return ActionAndItsValue(action, action_value)


def find_action_value(action: ActionPendulum, av_list: list[ActionAndItsValue]) -> ActionAndItsValue:
    for av in av_list:
        if av.action == action:
            return av
    raise ValueError(f"No value found for action {action}")
