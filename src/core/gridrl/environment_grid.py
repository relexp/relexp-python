"""Structural interface for a grid environment.

Java reference: core.gridrl.EnvironmentGridI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\EnvironmentGridI.java)

Java is a plain interface (``name()``, ``step(state, action)``,
``informer()``) with no default logic. Translated as a ``typing.Protocol``
rather than an ABC -- unlike ``InformerGridParamsI``, there is no shared
implementation to provide, so a structural (duck-typed) interface is
sufficient and avoids unnecessary Java-style inheritance boilerplate.
"""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentGridI(Protocol):
    def name(self) -> str:
        ...

    def step(self, state: StateGrid, action: ActionGrid) -> StepReturnGrid:
        ...

    def informer(self) -> InformerGridParamsI:
        ...
