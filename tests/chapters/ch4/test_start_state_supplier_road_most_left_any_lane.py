"""New test for the Road scenario's ``StartStateGridSupplierI`` actually
wired into the runner (no direct Java test exists for this one -- only
its sibling ``StartStateSupplierRoadXPos1AnyLane`` has a Java test, see
test_start_state_supplier_road_x_pos1_any_lane.py; added per this agent's
spec: "parameter handling").

Java reference: chapters.ch4.implem.blocked_road_lane.start_state_suppliers.StartStateSupplierRoadMostLeftAnyLane
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\start_state_suppliers\\StartStateSupplierRoadMostLeftAnyLane.java)

Picks uniformly at random from ``{(0,0), (0,1)}`` -- this is the supplier
``RoadRunnerFactory.produceDependencies()`` actually wires into all four
of the Road runner's trained variants (ch4-analysis.md section 3).
"""
from src.chapters.ch4.implem.blocked_road_lane.start_state_suppliers import (
    StartStateSupplierRoadMostLeftAnyLane,
)
from src.core.gridrl.state_grid import StateGrid


def test_environment_name():
    supplier = StartStateSupplierRoadMostLeftAnyLane.create()
    assert supplier.environment_name() == "Road"


def test_get_start_state_returns_one_of_the_two_valid_lanes():
    supplier = StartStateSupplierRoadMostLeftAnyLane.create()
    for _ in range(100):
        state = supplier.get_start_state()
        assert state in (StateGrid.of(0, 0), StateGrid.of(0, 1))


def test_both_lanes_are_reachable_over_many_draws():
    supplier = StartStateSupplierRoadMostLeftAnyLane.create()
    draws = {supplier.get_start_state() for _ in range(100)}
    assert draws == {StateGrid.of(0, 0), StateGrid.of(0, 1)}
