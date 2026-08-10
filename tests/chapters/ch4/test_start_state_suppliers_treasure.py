"""New test for the Treasure scenario's ``StartStateGridSupplierI``
actually wired into the runner (no direct Java test exists; added per
this agent's spec: "parameter handling").

Java reference: chapters.ch4.implem.treasure.start_state_suppliers.StartStateSupplierTreasureMostLeft
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\start_state_suppliers\\StartStateSupplierTreasureMostLeft.java)

Fixed (0, 1), matching ch4-analysis.md section 2/4/9's note that the
other two Treasure suppliers (``StartStateSupplierRandom``,
``StartStateSupplierPositionGiven``) are NOT used by chapter 4's own
runner -- ``StartStateSupplierRandom`` is unwired dead code from ch4's
perspective, and ``StartStateSupplierPositionGiven`` is documented as a
chapter-7-only dependency -- so neither is exercised here.
"""
from src.chapters.ch4.implem.treasure.start_state_suppliers import (
    StartStateSupplierTreasureMostLeft,
)
from src.core.gridrl.state_grid import StateGrid


def test_most_left_supplier_always_returns_0_1():
    supplier = StartStateSupplierTreasureMostLeft.create()
    for _ in range(5):
        assert supplier.get_start_state() == StateGrid.of(0, 1)


def test_most_left_supplier_environment_name():
    supplier = StartStateSupplierTreasureMostLeft.create()
    assert supplier.environment_name() == "Treasure"
