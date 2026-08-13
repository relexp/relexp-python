"""Tests for the new ``chapters.ch8.factory.agent_parking_parameters_factory``.

Java reference: chapters.ch8.factory.AgentParkingParametersFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\factory\\AgentParkingParametersFactory.java).

No dedicated Java test file exists. Pinned here per this agent's spec
("discount-factor behavior", "parameter handling") because
``forRunning``'s ``gamma=1.0`` is not an arbitrary constant -- ch8-analysis.md
section 1/6 explains it is what makes the differential-Sarsa TD target
mathematically exact for the average-reward formulation (Sutton & Barto
section 10.3); ``forTest``'s ``gamma=0.99`` is a discounted variant used
only by fast unit tests that don't depend on that exact identity. A
translator who "simplifies" by using the same gamma for both would
silently break this distinction.
"""
import pytest

from src.chapters.ch8.factory import agent_parking_parameters_factory


def test_for_test_values():
    p = agent_parking_parameters_factory.for_test()
    assert p.td_max == pytest.approx(1.0)
    assert p.default_value_state_action == pytest.approx(0.0)
    assert p.gamma == pytest.approx(0.99)


def test_for_running_values():
    p = agent_parking_parameters_factory.for_running()
    assert p.td_max == pytest.approx(100.0)
    assert p.default_value_state_action == pytest.approx(0.0)
    assert p.gamma == pytest.approx(1.0)


def test_for_running_gamma_is_undiscounted_unlike_for_test():
    assert agent_parking_parameters_factory.for_running().gamma == pytest.approx(1.0)
    assert agent_parking_parameters_factory.for_test().gamma < 1.0
