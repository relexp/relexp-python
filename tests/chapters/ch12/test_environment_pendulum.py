"""Tests for chapters.ch12's ``EnvironmentPendulum`` -- symplectic-Euler
inverted-pendulum physics.

Java reference: chapters.ch12.domain.inv_pendulum.environment.core.EnvironmentPendulum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\environment\\core\\EnvironmentPendulum.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestEnvironmentPendulum.java.

Physics (ch12-analysis.md section 2/6): ``angleAcc = (torque + length/2 *
sin(angle) * m * g) / inertia``; ``angleSpdNew = angleSpd + angleAcc*dt``;
``angleNew = angle + angleSpdNew*dt`` (uses the NEW speed -- the
"symplectic" part). ``isFail = |angleNew| > angleMax``; ``isTerminal =
isFail OR nSteps >= maxSteps``. Reward = ``lambdaEnLoss *
(-|torque*angleSpdNew|*dt) + lambdaFail*(rewardFail if isFail else 0)`` --
computed from the NEW state's angular speed, not the pre-step speed.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/environment/state_pendulum.py``
(``StatePendulum.of_start(angle, angular_speed)``),
``src/chapters/ch12/domain/inv_pendulum/environment/action_pendulum.py``
(``ActionPendulum`` Enum: CCW, N, CW),
``src/chapters/ch12/domain/inv_pendulum/environment/environment_pendulum.py``
(``EnvironmentPendulum.of(parameters)``, ``.parameters`` attribute,
``.step(state, action) -> StepReturnPendulum`` with ``.state_new``,
``.is_fail``, ``.is_terminal``, ``.reward``),
``src/chapters/ch12/factory/pendulum_parameters_factory.py``
(``create_for_test()``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.environment_pendulum import EnvironmentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.factory.pendulum_parameters_factory import create_for_test

TOL = 1e-6

START_STATE_UPRIGHT = StatePendulum.of_start(0.0, 0.0)


@pytest.fixture
def environment():
    return EnvironmentPendulum.of(create_for_test())


def test_zero_angle_zero_speed_zero_torque_stays_put_with_zero_reward(environment):
    result = environment.step(START_STATE_UPRIGHT, ActionPendulum.N)

    assert not result.is_terminal
    assert not result.is_fail
    assert result.state_new.angle == pytest.approx(0.0, abs=TOL)
    assert result.state_new.angular_speed == pytest.approx(0.0, abs=TOL)
    assert result.reward == pytest.approx(0.0, abs=TOL)


def test_zero_angle_zero_speed_clockwise_torque_pushes_positive_with_negative_reward(environment):
    result = environment.step(START_STATE_UPRIGHT, ActionPendulum.CW)

    assert not result.is_terminal
    assert not result.is_fail
    assert result.state_new.angle > 0
    assert result.state_new.angular_speed > 0
    assert result.reward < 0


def test_zero_angle_zero_speed_counter_clockwise_torque_pushes_negative_with_negative_reward(environment):
    result = environment.step(START_STATE_UPRIGHT, ActionPendulum.CCW)

    assert not result.is_terminal
    assert not result.is_fail
    assert result.state_new.angle < 0
    assert result.state_new.angular_speed < 0
    assert result.reward < 0


def test_large_angle_with_clockwise_torque_pushes_past_limit_and_fails(environment):
    pp = environment.parameters
    state = StatePendulum.of_start(pp.angle_max - TOL, 0.0)
    result = environment.step(state, ActionPendulum.CW)

    assert result.is_fail
    assert result.is_terminal
    assert result.state_new.angle > pp.angle_max
    # Fail penalty PLUS a nonzero energy-loss term -- strictly more
    # negative than rewardFail alone.
    assert result.reward < pp.reward_fail


def test_terminal_by_running_out_the_clock_is_not_a_failure(environment):
    """isTerminal can fire either via angle limit (isFail) OR via running
    out maxSteps -- the latter must NOT set isFail.

    CORRECTED (chapter-converter, documented per CLAUDE.md): Java's
    isTerminal check reads the PRE-step state's nSteps (`state.nSteps() >=
    parameters.maxSteps()`, the state passed INTO step(), not the stepped
    result) -- so the incoming state must already be AT max_steps() for
    this call to trip terminal-by-clock, not max_steps() - 1 (which the
    original test-writer draft used, off by one against the literal Java
    formula)."""
    pp = environment.parameters
    state = StatePendulum.of(0.0, 0.0, pp.max_steps())
    result = environment.step(state, ActionPendulum.N)

    assert result.is_terminal
    assert not result.is_fail
