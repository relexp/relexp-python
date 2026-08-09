"""Structural interface for supplying an episode/fit start state.

Java reference: core.gridrl.StartStateSupplierGridI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StartStateSupplierGridI.java)

(Java also has a near-duplicate ``StartStateGridSupplierI`` with an
identical signature -- appears to be legacy/unused duplication in the
Java repo; only ``StartStateSupplierGridI`` is referenced by chapter 3's
factories, so only that one is translated here.)

Plain interface, no default logic -- translated as a ``typing.Protocol``,
consistent with ``EnvironmentGridI``.
"""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierGridI(Protocol):
    def environment_name(self) -> str:
        ...

    def get_start_state(self) -> StateGrid:
        ...
