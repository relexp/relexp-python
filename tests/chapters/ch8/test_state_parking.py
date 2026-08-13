"""Tests for the new ``chapters.ch8.domain.environment.StateParking``.

Java reference: chapters.ch8.domain.environment.core.StateParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\core\\StateParking.java),
translated from TestStateParking.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestStateParking.java).

The single most important behavior of this class (ch8-analysis.md section
6, "State equality/hash intentionally ignores step count"): two states
with the same ``(n_occupied, fee)`` but different ``n_steps`` compare
EQUAL and hash the SAME -- this is what lets ``AgentMemory``'s dict stay
bounded at ``(n_spots+1) x 2 fees x 2 actions`` entries despite ``n_steps``
increasing every one of a 100,000-step run (see also
``noDuplicateStateActionObjectsInMemory`` in test_agent_memory.py, which
is the direct end-to-end proof of this same property one layer up).

Not translated: ``TestStateParking.testToString``'s exact literal
``"VariablesParking[nOccupied=10, fee=NotCharging]"`` string -- that is a
Java implementation detail (there is no ``VariablesParking`` wrapper class
in the Python port, see ch8-analysis.md section 2/10). Instead,
``test_str_does_not_depend_on_n_steps`` below preserves the MEANINGFUL
behavior Java's ``toString()`` happens to exhibit (it delegates to
``VariablesParking.toString()``, which omits ``nSteps``) without pinning
Java's exact formatting.
"""
import pytest

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import ZERO_STEPS, StateParking


def test_of_start_sets_zero_steps():
    state = StateParking.of_start(10, FeeEnum.NotCharging)
    assert state.n_occupied == 10
    assert state.fee == FeeEnum.NotCharging
    assert state.n_steps == 0


def test_of_sets_explicit_steps():
    state = StateParking.of(10, FeeEnum.NotCharging, 3)
    assert state.n_occupied == 10
    assert state.fee == FeeEnum.NotCharging
    assert state.n_steps == 3


def test_zero_steps_constant_is_zero():
    assert ZERO_STEPS == 0


# ---------------------------------------------------------------------------
# Equality / hashing ignore n_steps -- the chapter's central subtlety
# ---------------------------------------------------------------------------


def test_equal_occupancy_and_fee_but_different_n_steps_compare_equal():
    s1 = StateParking.of(4, FeeEnum.Charging, 0)
    s2 = StateParking.of(4, FeeEnum.Charging, 999)
    assert s1 == s2


def test_equal_occupancy_and_fee_but_different_n_steps_hash_the_same():
    s1 = StateParking.of(4, FeeEnum.Charging, 0)
    s2 = StateParking.of(4, FeeEnum.Charging, 999)
    assert hash(s1) == hash(s2)


def test_different_occupancy_is_not_equal():
    s1 = StateParking.of(4, FeeEnum.Charging, 0)
    s2 = StateParking.of(5, FeeEnum.Charging, 0)
    assert s1 != s2


def test_different_fee_is_not_equal():
    s1 = StateParking.of(4, FeeEnum.Charging, 0)
    s2 = StateParking.of(4, FeeEnum.NotCharging, 0)
    assert s1 != s2


def test_state_usable_as_dict_key_collapsing_on_n_steps():
    """Direct proof that a plain dict keyed on StateParking collapses
    step-varying instances into one slot -- the same mechanism
    AgentMemory's map relies on."""
    d = {}
    d[StateParking.of(2, FeeEnum.NotCharging, 0)] = "a"
    d[StateParking.of(2, FeeEnum.NotCharging, 1)] = "b"
    assert len(d) == 1
    assert d[StateParking.of(2, FeeEnum.NotCharging, 500)] == "b"


def test_str_does_not_depend_on_n_steps():
    s1 = StateParking.of(10, FeeEnum.NotCharging, 3)
    s2 = StateParking.of(10, FeeEnum.NotCharging, 999)
    assert str(s1) == str(s2)
