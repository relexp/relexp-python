"""Tests for chapters.ch10.cannon.domain.environment.EnvironmentCannon.

Java reference: chapters.ch10.cannon.domain.envrionment.EnvironmentCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\envrionment\\EnvironmentCannon.java
-- note: Java package name is misspelled "envrionment", a confirmed
pre-existing typo, not reproduced in the Python package name per
ch10-analysis.md section 9), translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestEnvironmentCannon.java.

Deterministic ballistic-range formula with a quadratic wind-resistance
correction:

    d = (1 - kp*v0^2) * v0^2 * sin(2*angle) / g
    reward = -abs(d - target_distance)

No randomness at all (unlike the bandit environment) -- given the same
action, step() always returns the same result.

Assumed module paths:
``src/chapters/ch10/cannon/domain/environment/environment_cannon.py`` --
class ``EnvironmentCannon`` with ``.of(parameters)``,
``.step(action: float) -> StepReturnCannon``.
``src/chapters/ch10/factory/factory_environment_parameters_cannon.py``
-- ``create_default()`` (windResistanceCoefficient=1e-5, speedInit=300.0,
constantOfGravity=9.81, distanceTarget=800).
"""
import math

import pytest

from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default

TOL = 1e-5


@pytest.fixture
def environment():
    return EnvironmentCannon.of(create_default())


def test_given_45_degrees_then_correct(environment):
    action = math.pi / 4  # 45 degrees
    sr = environment.step(action)
    assert sr.reward < 0
    assert sr.distance == pytest.approx(1000.0, abs=500)
    assert sr.angle == pytest.approx(action, abs=TOL)


def test_given_22d5_degrees_then_correct(environment):
    action = math.pi / 8  # 22.5 degrees
    sr = environment.step(action)
    assert sr.reward < 0
    assert sr.distance == pytest.approx(1000.0, abs=500)
    assert sr.angle == pytest.approx(action, abs=TOL)


def test_step_is_deterministic_given_the_same_action(environment):
    """Additional: unlike EnvironmentBandit, EnvironmentCannon's step()
    involves no randomness -- repeated calls with the same action must
    return bit-identical results."""
    action = math.pi / 6
    first = environment.step(action)
    second = environment.step(action)
    assert first.reward == pytest.approx(second.reward, abs=1e-12)
    assert first.distance == pytest.approx(second.distance, abs=1e-12)


def test_reward_matches_closed_form_ballistic_formula(environment):
    action = 0.3
    kp, v0, g, target = 1e-5, 300.0, 9.81, 800.0
    v0_sqr = v0 ** 2
    expected_d = (1 - kp * v0_sqr) * v0_sqr * math.sin(2 * action) / g
    expected_reward = -abs(expected_d - target)
    sr = environment.step(action)
    assert sr.distance == pytest.approx(expected_d, rel=1e-9)
    assert sr.reward == pytest.approx(expected_reward, rel=1e-9)


def test_zero_angle_gives_zero_distance(environment):
    """sin(0) == 0 -- firing at angle 0 should travel no distance at
    all, a useful boundary sanity check on the formula."""
    sr = environment.step(0.0)
    assert sr.distance == pytest.approx(0.0, abs=1e-9)
