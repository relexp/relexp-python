"""Tests for chapters.ch12's ``PendulumScaler``.

Java reference: chapters.ch12.domain.inv_pendulum.agent.memory.PendulumScaler
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\agent\\memory\\PendulumScaler.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestPendulumScaler.java.

Two ``ScalerLinear``s (see ``tests/core/gadget/math/test_scaler_linear.py``
for the generic core module): angle
``[-angleMaxMagnitude, angleMaxMagnitude] -> [netInMin, netInMax]``;
angular speed ``[-angularSpeedMaxMagnitude, angularSpeedMaxMagnitude] ->
[netInMin, netInMax]``. ``AgentParametersFactory.createForTest()`` uses
``angleMaxMagnitude=1, angularSpeedMaxMagnitude=2, netInMin=-1, netInMax=1``
-- angle is an identity map (domain == range), angular speed is a
half-scale map.

Only network INPUTS are normalized this way; network OUTPUTS (Q-values)
are used raw/unscaled everywhere in this chapter (ch12-analysis.md section
6) -- see ``test_agent_pendulum.py`` for that behavior, not tested here.

Assumed module path: ``src/chapters/ch12/domain/inv_pendulum/agent/pendulum_scaler.py``
(``PendulumScaler.of(agent_parameters)``, ``.normalise_angle(angle)``,
``.normalise_angular_speed(angular_speed)``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.agent.pendulum_scaler import PendulumScaler
from src.chapters.ch12.factory.agent_parameters_factory import create_for_test

TOL = 1e-6


@pytest.fixture
def scaler():
    return PendulumScaler.of(create_for_test())


def test_normalise_angle_is_identity_when_domain_equals_range(scaler):
    assert scaler.normalise_angle(0.5) == pytest.approx(0.5, abs=TOL)


def test_normalise_angular_speed_is_half_scale(scaler):
    assert scaler.normalise_angular_speed(0.5) == pytest.approx(0.25, abs=TOL)


def test_normalise_angle_maps_the_max_magnitude_to_net_in_max(scaler):
    ap = create_for_test()
    assert scaler.normalise_angle(ap.angle_max_magnitude) == pytest.approx(ap.net_in_max, abs=TOL)
    assert scaler.normalise_angle(-ap.angle_max_magnitude) == pytest.approx(ap.net_in_min, abs=TOL)


def test_normalise_angular_speed_maps_the_max_magnitude_to_net_in_max(scaler):
    ap = create_for_test()
    assert scaler.normalise_angular_speed(ap.angular_speed_max_magnitude) == pytest.approx(ap.net_in_max, abs=TOL)
    assert scaler.normalise_angular_speed(-ap.angular_speed_max_magnitude) == pytest.approx(ap.net_in_min, abs=TOL)
