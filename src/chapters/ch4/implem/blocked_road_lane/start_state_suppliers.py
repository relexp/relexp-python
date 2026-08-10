"""Blocked Road Lane start-state suppliers.

Uniform random pick over two candidate start positions: one at x=0
(wired into the runner) and one at x=1 (used only in tests).
"""
from __future__ import annotations

import random

from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierRoadMostLeftAnyLane:
    @staticmethod
    def create() -> "StartStateSupplierRoadMostLeftAnyLane":
        return StartStateSupplierRoadMostLeftAnyLane()

    def environment_name(self) -> str:
        return EnvironmentRoad.NAME

    def get_start_state(self) -> StateGrid:
        valid_start_states = [StateGrid.of(0, 0), StateGrid.of(0, 1)]
        return random.choice(valid_start_states)


class StartStateSupplierRoadXPos1AnyLane:
    @staticmethod
    def create() -> "StartStateSupplierRoadXPos1AnyLane":
        return StartStateSupplierRoadXPos1AnyLane()

    def environment_name(self) -> str:
        return EnvironmentRoad.NAME

    def get_start_state(self) -> StateGrid:
        valid_start_states = [StateGrid.of(1, 0), StateGrid.of(1, 1)]
        return random.choice(valid_start_states)
