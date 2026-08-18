"""Tests for chapters.ch13's ``EnvironmentLane`` -- the continuous-state
car lane-change scenario (bicycle/single-track kinematic model).

Java reference: ``chapters.ch13.implem.lane_change.EnvironmentLane``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\implem\\lane_change\\EnvironmentLane.java).

Reward = ``rewardHeadingDotChange`` (penalize any change in
heading-angle-derivative between old and new state, a proxy for "penalize
changing the steering angle") + ``rewardCorrectYPos`` (bonus for landing
within margin of the target lane) + ``rewardFail`` (penalty for leaving
``[yPosDitch, 0]``) -- all three ADDITIVE and independent
(ch13-analysis.md section 2/6).

Assumed API: ``EnvironmentLane.create(parameters) -> EnvironmentLane``
(Java itself names this factory method ``create``, unlike
``EnvironmentJumper.of`` -- preserved 1:1, not worth "fixing" the Java
inconsistency), ``environment.parameters`` (a plain attribute -- Java's
``getParameters()`` is a simple field getter, not a derived value, so per
CLAUDE.md's "avoid unnecessary getters" it is NOT mirrored as a Python
method), ``environment.step(state, action) -> StepReturn``,
``StateLane.of(x, y, heading_angle_dot, heading_angle)`` (time defaults to
0), ``StateLane.of_with_time(x, y, heading_angle_dot, heading_angle,
time)``, ``state.copy()``.
"""
import pytest

from src.chapters.ch13.factory.lane_change.lane_change_parameters_factory import produce
from src.chapters.ch13.implem.lane_change.action_lane import ActionLane
from src.chapters.ch13.implem.lane_change.environment_lane import EnvironmentLane
from src.chapters.ch13.implem.lane_change.state_lane import StateLane


@pytest.fixture
def environment_and_state0():
    environment = EnvironmentLane.create(produce())
    state0 = StateLane.of(0, 0, 0, 0)
    return environment, state0


def test_next_state_changes_state_and_advances_time(environment_and_state0):
    environment, state0 = environment_and_state0
    state_new = environment.step(state0, ActionLane.POS).state_new
    assert state_new != state0
    assert state_new.time > 0


def test_is_fail_after_two_steps_with_a_steering_reversal(environment_and_state0):
    """direct heading change, delayed y-pos change: POS then ZERO drives
    y out of bounds."""
    environment, state0 = environment_and_state0
    sr = environment.step(state0, ActionLane.POS)
    sr = environment.step(sr.state_new, ActionLane.ZERO)
    assert sr.is_fail is True


def test_is_terminal_when_time_already_at_or_past_time_max(environment_and_state0):
    environment, _ = environment_and_state0
    state = StateLane.of_with_time(0, 0, 0, 0, 10)
    is_terminal = environment.step(state, ActionLane.POS).is_terminal
    assert is_terminal is True


def test_first_steering_action_is_penalized_with_no_other_reward_active(environment_and_state0):
    environment, state0 = environment_and_state0
    reward = environment.step(state0, ActionLane.NEG).reward
    assert reward == pytest.approx(environment.parameters.r_change_steering)


def test_lane_change_sequence_reaches_below_zero_with_bonus_and_penalty_combined(environment_and_state0):
    environment, state0 = environment_and_state0
    actions = [
        ActionLane.NEG, ActionLane.NEG, ActionLane.NEG,
        ActionLane.POS, ActionLane.POS, ActionLane.POS,
        ActionLane.ZERO,
    ]
    sr = _many_steps(environment, actions, state0.copy())
    settings = environment.parameters
    assert sr.state_new.y < 0
    assert sr.reward == pytest.approx(settings.r_correct_y_pos + settings.r_change_steering, abs=0.01)


def test_ditch_sequence_ends_in_fail_reward_only(environment_and_state0):
    environment, state0 = environment_and_state0
    actions = [
        ActionLane.NEG, ActionLane.NEG, ActionLane.NEG,
        ActionLane.ZERO, ActionLane.ZERO, ActionLane.ZERO, ActionLane.ZERO, ActionLane.ZERO,
    ]
    sr = _many_steps(environment, actions, state0.copy())
    settings = environment.parameters
    assert sr.state_new.y < settings.y_pos_ditch
    assert sr.reward == pytest.approx(settings.r_fail, abs=0.01)


def _many_steps(environment, actions, s):
    sr = None
    for action in actions:
        sr = environment.step(s, action)
        s = sr.state_new.copy()
    return sr
