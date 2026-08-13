"""Tests for the new ``chapters.ch8.factory.parking_parameters_factory``.

Java reference: chapters.ch8.factory.ParkingParametersFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\factory\\ParkingParametersFactory.java).

No dedicated Java test file exists (every ch8 Java test calls
``ParkingParametersFactory.forTest()``/``forRunning()`` directly). Pinned
here per this agent's spec ("parameter handling") because ``forRunning``
changes FIVE fields relative to ``forTest`` at once (ch8-analysis.md
section 2) -- easy to drop one silently during translation, especially
since ``.withNSpots(5)`` is a literal no-op in the Java source (nSpots is
already 5) and could be mistaken for dead code worth cutting.
"""
import pytest

from src.chapters.ch8.factory import parking_parameters_factory


def test_for_test_values():
    p = parking_parameters_factory.for_test()
    assert p.n_spots == 5
    assert p.fee_charging == pytest.approx(2.0)
    assert p.fee_no_charging == pytest.approx(1.0)
    assert p.prob_arriving == pytest.approx(0.2)
    assert p.prob_departing == pytest.approx(0.1)
    assert p.prob_charging_request == pytest.approx(0.5)
    assert p.max_steps == 10


def test_for_running_values():
    p = parking_parameters_factory.for_running()
    assert p.n_spots == 5
    assert p.max_steps == 100_000
    assert p.fee_charging == pytest.approx(2.0)
    assert p.fee_no_charging == pytest.approx(1.0)
    assert p.prob_arriving == pytest.approx(1.0)
    assert p.prob_departing == pytest.approx(0.2)


def test_for_running_keeps_for_tests_prob_charging_request():
    """``probChargingRequest`` is unused/dead data (ch8-analysis.md
    section 2/10), but ``forRunning`` never overrides it -- it should
    still carry ``forTest``'s value through by construction."""
    assert (parking_parameters_factory.for_running().prob_charging_request
            == pytest.approx(parking_parameters_factory.for_test().prob_charging_request))


def test_for_test_and_for_running_are_independent_instances():
    """Regression guard against a factory that accidentally returns a
    shared mutable object -- each call should be independently usable
    (e.g. by a test that mutates one copy via dataclasses.replace)."""
    a = parking_parameters_factory.for_test()
    b = parking_parameters_factory.for_test()
    assert a == b
    assert a is not b
