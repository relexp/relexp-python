"""Chapter-3 start-state suppliers implementing ``StartStateSupplierGridI``.

``StartStateSupplierGridRandomSplitting`` is the one wired into the
runner; it picks uniformly at random among all valid non-wall states.
``StartStateSupplierGridMostLeftSplitting`` always returns the fixed
state (0,1) and is unused.
"""
from __future__ import annotations

import random

from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierGridMostLeftSplitting:
    @staticmethod
    def create() -> "StartStateSupplierGridMostLeftSplitting":
        return StartStateSupplierGridMostLeftSplitting()

    def environment_name(self) -> str:
        return "SplittingPath"

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 1)


class StartStateSupplierGridRandomSplitting:
    @staticmethod
    def create() -> "StartStateSupplierGridRandomSplitting":
        return StartStateSupplierGridRandomSplitting()

    def environment_name(self) -> str:
        return "SplittingPath"

    def get_start_state(self) -> StateGrid:
        # Local import avoids a module-load cycle between factory.* and
        # implem.* (mirrors Java's own per-call
        # EnvironmentParametersSplittingFactory.produce() rebuild).
        from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
            produce,
        )

        parameters = produce()
        informer = InformerSplitting.create(parameters)
        return random.choice(list(informer.get_all_states()))
