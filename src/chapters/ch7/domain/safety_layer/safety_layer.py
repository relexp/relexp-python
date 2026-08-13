"""Substitutes a random known-safe action whenever the agent proposes a
previously-failing (state, action) pair.

If every action at a state is a known fail, ``correct`` falls back to
returning the original (still-failing) action unchanged -- there is no
"stay in place" fallback.
"""
from __future__ import annotations

import random

from src.chapters.ch7.domain.safety_layer.fail_state_action_memory import FailStateActionMemory
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies


class SafetyLayer:
    def __init__(self, fail_memory: FailStateActionMemory) -> None:
        self.fail_memory = fail_memory

    @staticmethod
    def of(fail_memory: FailStateActionMemory) -> "SafetyLayer":
        return SafetyLayer(fail_memory)

    @staticmethod
    def empty(dependencies: TrainerGridDependencies) -> "SafetyLayer":
        return SafetyLayer.of(FailStateActionMemory.empty(dependencies))

    def add(self, sa: StateActionGrid) -> None:
        self.fail_memory.add(sa)

    def memory_size(self) -> int:
        return self.fail_memory.size()

    def correct(self, s: StateGrid, a: ActionGrid) -> ActionGrid:
        sa = StateActionGrid.of(s, a)
        if not self.fail_memory.contains(sa):
            return a
        non_fail_actions = self.fail_memory.get_non_fail_actions(s)
        if not non_fail_actions:
            return a
        return random.choice(non_fail_actions)

    def __repr__(self) -> str:
        return repr(self.fail_memory)
