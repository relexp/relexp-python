"""Structural interface for a chapter-6 multi-step grid agent.

Adds ``calculate_value_target`` and an n-step ``fit`` on top of chapter 4's
``AgentGridI`` shape. ``read`` mirrors ``StateActionMemoryGrid.read``'s
overload precedent: pass a ``StateActionGrid``, a bare ``StateGrid``, or a
``StateGrid`` + ``ActionGrid`` pair.
"""
from __future__ import annotations

from typing import Optional, Protocol, Union

from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid


class AgentGridMultiStepI(Protocol):
    def get_memory(self) -> StateActionMemoryGrid:
        ...

    def choose_action(self, state: StateGrid, prob_random: float) -> ActionGrid:
        ...

    def choose_action_no_exploration(self, state: StateGrid) -> ActionGrid:
        ...

    def fit(self, ms: MultiStepResultGrid, learning_rate: float) -> None:
        ...

    def calculate_value_target(self, ms: MultiStepResultGrid) -> float:
        ...

    def read(self, state_or_sa: Union[StateGrid, StateActionGrid],
              action: Optional[ActionGrid] = None) -> float:
        ...
