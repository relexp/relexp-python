"""Tests for the new ``chapters.ch8.domain.environment.start_state_supplier``.

Java reference: chapters.ch8.domain.environment.startstate_supplier.StartStateSupplier
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\startstate_supplier\\StartStateSupplier.java),
translated from TestStartStateSupplierEnum.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestStartStateSupplierEnum.java).

DEVIATION from a literal translation (documented in ch8-test-notes.md,
per ch8-analysis.md section 4/10's own recommendation): Java's
``StartStateSupplier`` is a 3-member enum where two members
(``ZEROOCCUP_RANDOMFEE``, ``RANDOMOCCUP_RANDOMFEE``) build a supplier via
``.of(parkingParameters)`` and a third (``DEFINED``) instead requires the
special-cased ``.ofDefined(nOccup, fee)`` and THROWS
``IllegalArgumentException`` if ``.of(...)`` is called on it. This Python
port replaces the enum with three plain factory functions returning a
``Callable[[], StateParking]`` (a ``StartStateSupplier`` type alias) --
each function only knows how to do the one thing it's for, so there is no
"wrong method on this variant" case left to test or throw for. This is a
judgment call, not a forced rename: the throwing behavior was purely a
side effect of cramming three different construction strategies into one
Java enum's two methods, not RL-meaningful behavior worth preserving.
"""
import pytest

from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.factory import parking_parameters_factory


@pytest.fixture
def parameters():
    return parking_parameters_factory.for_test()


def test_of_defined_round_trips_exact_occupancy_and_fee():
    supplier = start_state_supplier.of_defined(5, FeeEnum.NotCharging)
    state = supplier()
    assert state.n_occupied == 5
    assert state.fee == FeeEnum.NotCharging
    assert state.n_steps == 0


def test_random_occup_random_fee_occupancy_in_inclusive_range(parameters):
    supplier = start_state_supplier.random_occup_random_fee(parameters)
    for _ in range(50):
        state = supplier()
        assert 0 <= state.n_occupied <= parameters.n_spots
        assert state.fee in FeeEnum.all_fees()


def test_random_occup_random_fee_can_reach_both_endpoints(parameters):
    """Java's range is inclusive (``getRandomIntNumber(0, nSpots+1)``,
    i.e. up to and including nSpots) -- confirm the Python port doesn't
    silently narrow it to an exclusive upper bound."""
    occupancies = {start_state_supplier.random_occup_random_fee(parameters)().n_occupied for _ in range(300)}
    assert 0 in occupancies
    assert parameters.n_spots in occupancies


def test_zero_occup_random_fee_occupancy_always_zero(parameters):
    supplier = start_state_supplier.zero_occup_random_fee(parameters)
    for _ in range(20):
        state = supplier()
        assert state.n_occupied == 0
        assert state.fee in FeeEnum.all_fees()
