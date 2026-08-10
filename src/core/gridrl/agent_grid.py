"""Structural interface for agents that act in a grid environment.

Java reference: core.gridrl.AgentGridI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\AgentGridI.java)

Plain interface, no default logic -- translated as a ``typing.Protocol``,
consistent with ``EnvironmentGridI``/``StartStateSupplierGridI``. Java's
``getAgentParameters()`` getter is exposed as the ``agent_parameters``
property, matching this codebase's established @Getter-to-attribute
convention (e.g. ch3's ``dependencies.memory``).
"""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid


class AgentGridI(Protocol):
    agent_parameters: AgentGridParameters

    def choose_action(self, state: StateGrid, prob_random: float) -> ActionGrid:
        ...

    def choose_action_no_exploration(self, state: StateGrid) -> ActionGrid:
        ...

    def fit_memory(self, experience: ExperienceGrid, learning_rate: float) -> None:
        ...

    def calculate_value_target(self, e: ExperienceGrid) -> float:
        ...

    def read_value(self, state: StateGrid) -> float:
        ...

    def read(self, state: StateGrid, action: ActionGrid) -> float:
        ...

    def get_number_of_items_in_memory(self) -> int:
        ...
