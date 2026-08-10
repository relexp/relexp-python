"""Tests for ``implem.dice.start_state_supplier_dice.StartStateSupplierDice``.

Java reference: chapters.ch5.implem.dice.StartStateSupplierDice
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\StartStateSupplierDice.java)

No Java test exists; added per this agent's spec ("episode reset").
Java: always returns ``StateDice.start()`` = ``(sum=0, count=0)`` --
unlike walk's start supplier, this one is fully deterministic (no RNG).
"""
from src.chapters.ch5.implem.dice.start_state_supplier_dice import (
    StartStateSupplierDice,
)
from src.chapters.ch5.implem.dice.state_dice import StateDice


def test_environment_name():
    supplier = StartStateSupplierDice.create()
    assert supplier.environment_name() == "Dice"


def test_start_state_is_always_sum_zero_count_zero():
    supplier = StartStateSupplierDice.create()
    for _ in range(10):
        assert supplier.get_start_state() == StateDice.of(0, 0)
