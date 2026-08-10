"""Translated from TestStartStateSupplierRoadXPos1AnyLane.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch4\\TestStartStateSupplierRoadXPos1AnyLane.java).

``StartStateSupplierRoadXPos1AnyLane`` picks uniformly at random from
``{(1,0), (1,1)}``. Not wired into the Road runner (which uses
``StartStateSupplierRoadMostLeftAnyLane``, see
test_start_state_supplier_road_most_left_any_lane.py), but has its own
dedicated Java test -- translated directly here. The Java test's
``Counter``-based tally (``core.foundation.gadget.cond.Counter``) is
translated as plain Python counting; the ``ConditionalsUtil.executeIfTrue``
callback indirection is Java ceremony with no Python equivalent needed.
"""
from src.chapters.ch4.implem.blocked_road_lane.start_state_suppliers import (
    StartStateSupplierRoadXPos1AnyLane,
)
from src.core.gridrl.state_grid import StateGrid


def test_create_returns_an_instance():
    supplier = StartStateSupplierRoadXPos1AnyLane.create()
    assert supplier is not None


def test_environment_name():
    supplier = StartStateSupplierRoadXPos1AnyLane.create()
    assert supplier.environment_name() == "Road"


def test_get_start_state_returns_one_of_the_two_valid_lanes():
    supplier = StartStateSupplierRoadXPos1AnyLane.create()
    state = supplier.get_start_state()
    assert state == StateGrid.of(1, 0) or state == StateGrid.of(1, 1)


def test_get_start_state_reaches_both_lanes_over_multiple_calls():
    supplier = StartStateSupplierRoadXPos1AnyLane.create()
    count_lane_0 = 0
    count_lane_1 = 0
    for _ in range(100):
        state = supplier.get_start_state()
        if state == StateGrid.of(1, 0):
            count_lane_0 += 1
        if state == StateGrid.of(1, 1):
            count_lane_1 += 1
    assert count_lane_0 > 0
    assert count_lane_1 > 0
