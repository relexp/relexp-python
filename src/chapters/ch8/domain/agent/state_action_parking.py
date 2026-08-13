"""Hashable ``(state, action)`` key for ``AgentMemory``'s tabular value
store. Hashing/equality delegate to ``StateParking``'s own (which already
ignores ``n_steps``), so this key inherits that step-count collapsing.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.state_parking import StateParking


@dataclass(frozen=True)
class StateActionParking:
    state: StateParking
    action: ActionParking

    @staticmethod
    def of(state: StateParking, action: ActionParking) -> "StateActionParking":
        return StateActionParking(state, action)
