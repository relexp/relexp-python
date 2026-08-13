"""Tests for the new ``chapters.ch8.domain.environment.FeeEnum``.

Java reference: chapters.ch8.domain.environment.core.FeeEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\core\\FeeEnum.java),
translated from TestFeeEnum.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestFeeEnum.java).

Ordinals matter here: ``AgentMemoryFactory.getMockedValue`` (Java) uses
``a.ordinal()``, and the analogous Python fixture in test_agent_memory.py
relies on ``FeeEnum``/``ActionParking`` members sorting the same way as
Java's declaration order (``NotCharging`` before ``Charging``, ordinals
0/1) -- pinned explicitly here so a reordering doesn't silently break
that other test's fixture math.
"""
import pytest

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.factory import parking_parameters_factory


@pytest.fixture
def parameters():
    return parking_parameters_factory.for_test()


def test_fee_value_not_charging_uses_fee_no_charging(parameters):
    assert FeeEnum.NotCharging.fee_value(parameters) == pytest.approx(parameters.fee_no_charging)


def test_fee_value_charging_uses_fee_charging(parameters):
    assert FeeEnum.Charging.fee_value(parameters) == pytest.approx(parameters.fee_charging)


def test_not_charging_ordinal_is_zero():
    assert FeeEnum.NotCharging.value == 0


def test_charging_ordinal_is_one():
    assert FeeEnum.Charging.value == 1


def test_all_fees_contains_both_members_in_ordinal_order():
    assert FeeEnum.all_fees() == [FeeEnum.NotCharging, FeeEnum.Charging]


def test_random_returns_a_member_of_all_fees():
    for _ in range(20):
        assert FeeEnum.random() in FeeEnum.all_fees()
