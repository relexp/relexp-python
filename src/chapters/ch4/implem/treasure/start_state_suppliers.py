"""Treasure Hunt start-state suppliers.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\
start_state_suppliers):
* StartStateSupplierTreasureMostLeft.java -- fixed (0,1); WIRED into
  ``TreasureRunnerFactory`` (the runner's actual supplier).
* StartStateSupplierRandom.java -- rejection-sampled random non-terminal/
  non-wall/non-fail state; rebuilds ``InformerTreasure`` fresh on every
  call (mirrors Java exactly). NOT wired into ch4's own runner
  (ch4-analysis.md section 2/4/9).
* StartStateSupplierPositionGiven.java -- fixed, constructor-injected
  state. Documented as a chapter-7-only dependency, not used by chapter 4.
"""
from __future__ import annotations

import random

from src.chapters.ch4.implem.treasure.core.environment_parameters_treasure import (
    EnvironmentParametersTreasure,
)
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierTreasureMostLeft:
    @staticmethod
    def create() -> "StartStateSupplierTreasureMostLeft":
        return StartStateSupplierTreasureMostLeft()

    def environment_name(self) -> str:
        return EnvironmentTreasure.NAME

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 1)


class StartStateSupplierRandom:
    def __init__(self, parameters: EnvironmentParametersTreasure) -> None:
        self.parameters = parameters

    @staticmethod
    def create(parameters: EnvironmentParametersTreasure) -> "StartStateSupplierRandom":
        return StartStateSupplierRandom(parameters)

    def environment_name(self) -> str:
        return EnvironmentTreasure.NAME

    def get_start_state(self) -> StateGrid:
        informer = InformerTreasure.create(self.parameters)
        x_min, x_max = informer.get_pos_x_min_max()
        y_min, y_max = informer.get_pos_y_min_max()
        while True:
            x = random.randrange(x_min, x_max - 1)
            y = random.randrange(y_min, y_max - 1)
            state = StateGrid.of(x, y)
            is_not_valid = (informer.is_terminal_non_fail(state)
                             or informer.is_wall(state)
                             or informer.is_fail(state))
            if not is_not_valid:
                return state


class StartStateSupplierPositionGiven:
    def __init__(self, state: StateGrid) -> None:
        self.state = state

    @staticmethod
    def create(state: StateGrid) -> "StartStateSupplierPositionGiven":
        return StartStateSupplierPositionGiven(state)

    def environment_name(self) -> str:
        return EnvironmentTreasure.NAME

    def get_start_state(self) -> StateGrid:
        return self.state
