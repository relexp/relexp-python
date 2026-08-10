"""Cliff Walk start-state suppliers.

Three variants: fixed lower-left (0,0); x=0 with uniformly random y (the
one wired into the runner); and rejection-sampled random, non-terminal
(x,y). All implement the structural ``StartStateSupplierGridI`` protocol.
"""
from __future__ import annotations

import random

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierCliffLowerLeft:
    @staticmethod
    def create() -> "StartStateSupplierCliffLowerLeft":
        return StartStateSupplierCliffLowerLeft()

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 0)


class StartStateSupplierCliffXis0RandomY:
    def __init__(self, environment: EnvironmentCliff) -> None:
        self._environment = environment

    @staticmethod
    def of(environment: EnvironmentCliff) -> "StartStateSupplierCliffXis0RandomY":
        return StartStateSupplierCliffXis0RandomY(environment)

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        y_min, y_max = self._environment.informer().get_pos_y_min_max()
        y = random.randrange(y_min, y_max - 1)  # Java: getRandomIntNumber(y_min, y_max-1) -> [y_min, y_max-1)
        return StateGrid.of(0, y)


class StartStateSupplierCliffRandomNotTerminal:
    def __init__(self, environment: EnvironmentCliff) -> None:
        self._environment = environment

    @staticmethod
    def of(environment: EnvironmentCliff) -> "StartStateSupplierCliffRandomNotTerminal":
        return StartStateSupplierCliffRandomNotTerminal(environment)

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        informer = self._environment.informer()
        while True:
            x_min, x_max = informer.get_pos_x_min_max()
            y_min, y_max = informer.get_pos_y_min_max()
            x = random.randrange(x_min, x_max - 1)
            y = random.randrange(y_min, y_max - 1)
            state = StateGrid.of(x, y)
            if not informer.is_terminal(state):
                return state
