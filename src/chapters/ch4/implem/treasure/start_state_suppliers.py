"""Treasure Hunt start-state suppliers.

Includes a fixed start position (wired into the runner), a rejection-
sampled random valid state, and a fixed constructor-injected state.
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
