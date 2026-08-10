"""Fixed policy for the random-walk MC example: ignores the state
entirely and always chooses uniformly between the two walk actions.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.implem.walk.action_walk import ActionWalk


@dataclass
class PolicyMcWalk:
    @staticmethod
    def create() -> "PolicyMcWalk":
        return PolicyMcWalk()

    def choose_action(self, state: object) -> ActionWalk:
        return ActionWalk.random()
