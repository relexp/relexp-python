"""Tests for the new ``chapters.ch8.domain.environment.ParkingParameters``.

Java reference: chapters.ch8.domain.environment.param.ParkingParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\param\\ParkingParameters.java).

No dedicated Java test file exists (exercised only indirectly through
``EnvironmentParking``). Added directly per this agent's spec
("parameter handling", "terminal states") since this class owns the
stochastic arrival/departure gates and the terminal-state check that
``EnvironmentParking.step`` depends on -- ch8-analysis.md section 6 point
4 calls out ``is_max_steps_exceeded`` as the single most error-prone
boundary in the whole chapter (it must be evaluated on the PRE-transition
state, not the post-transition one; that ordering is pinned at the
``EnvironmentParking``/``TrainerParking`` level in
test_environment_parking.py / test_trainer_parking.py, but the boundary
condition itself -- ``>=``, not ``>`` -- is pinned here in isolation).
"""
import dataclasses

import pytest

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.factory import parking_parameters_factory


@pytest.fixture
def parameters():
    return parking_parameters_factory.for_test()


def test_is_arriving_always_true_at_probability_one(parameters):
    p = dataclasses.replace(parameters, prob_arriving=1.0)
    assert all(p.is_arriving() for _ in range(20))


def test_is_arriving_always_false_at_probability_zero(parameters):
    p = dataclasses.replace(parameters, prob_arriving=0.0)
    assert not any(p.is_arriving() for _ in range(20))


def test_is_departing_always_true_at_probability_one(parameters):
    p = dataclasses.replace(parameters, prob_departing=1.0)
    assert all(p.is_departing() for _ in range(20))


def test_is_departing_always_false_at_probability_zero(parameters):
    p = dataclasses.replace(parameters, prob_departing=0.0)
    assert not any(p.is_departing() for _ in range(20))


def test_is_max_steps_exceeded_false_strictly_below_max_steps(parameters):
    p = dataclasses.replace(parameters, max_steps=5)
    state = StateParking.of(0, FeeEnum.NotCharging, 4)
    assert not p.is_max_steps_exceeded(state)


def test_is_max_steps_exceeded_true_at_exactly_max_steps(parameters):
    p = dataclasses.replace(parameters, max_steps=5)
    state = StateParking.of(0, FeeEnum.NotCharging, 5)
    # The boundary is inclusive (>=), matching Java's isMaxStepsExceeded --
    # this is what produces the "max_steps + 1 total steps" off-by-one
    # documented in ch8-analysis.md section 6 point 4.
    assert p.is_max_steps_exceeded(state)


def test_is_max_steps_exceeded_true_above_max_steps(parameters):
    p = dataclasses.replace(parameters, max_steps=5)
    state = StateParking.of(0, FeeEnum.NotCharging, 6)
    assert p.is_max_steps_exceeded(state)


def test_n_occup_as_int_rounds_up():
    p = parking_parameters_factory.for_test()
    assert p.n_occup_as_int(2.1) == 3
    assert p.n_occup_as_int(2.0) == 2
    assert p.n_occup_as_int(0.0) == 0
