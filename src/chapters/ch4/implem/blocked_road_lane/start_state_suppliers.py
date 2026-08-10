"""Blocked Road Lane start-state suppliers.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\
blocked_road_lane\\start_state_suppliers):
* StartStateSupplierRoadMostLeftAnyLane.java -- uniform pick from
  {(0,0), (0,1)}; WIRED into ``RoadRunnerFactory`` (all four of the Road
  runner's trained variants).
* StartStateSupplierRoadXPos1AnyLane.java -- uniform pick from
  {(1,0), (1,1)}; NOT wired into the runner, but has its own dedicated
  Java test.

Java samples via ``RandUtil.getRandomIntNumber(0, list.size())`` --
a uniform pick over a 2-element list, equivalent to ``random.choice``.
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
