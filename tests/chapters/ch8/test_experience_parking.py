"""Tests for the new ``chapters.ch8.domain.agent.ExperienceParking``.

Java reference: chapters.ch8.domain.agent.core.ExperienceParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\agent\\core\\ExperienceParking.java).

No dedicated Java test file exists (exercised only indirectly through
``AgentParking``/``TrainerParking``). Added directly per this agent's
spec ("rewards") because ``delta_reward()`` (``reward - reward_average``)
is the numerator of the differential-Sarsa TD target (ch8-analysis.md
section 1/6) -- getting its sign or operand order backwards would flip
the sign of the entire average-reward correction.
"""
import pytest

from src.chapters.ch8.domain.agent.experience_parking import ExperienceParking
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.domain.environment.step_return_parking import StepReturnParking


def test_delta_reward_is_reward_minus_reward_average():
    exp = ExperienceParking(
        state=StateParking.of_start(0, FeeEnum.NotCharging),
        action=ActionParking.ACCEPT,
        reward=5.0,
        state_new=StateParking.of_start(1, FeeEnum.NotCharging),
        action_new=ActionParking.ACCEPT,
        reward_average=2.0,
        is_park=True,
        is_departing=False,
        is_terminal=False,
    )
    assert exp.delta_reward() == pytest.approx(3.0)


def test_delta_reward_can_be_negative_when_reward_average_exceeds_reward():
    exp = ExperienceParking(
        state=StateParking.of_start(0, FeeEnum.NotCharging),
        action=ActionParking.REJECT,
        reward=0.0,
        state_new=StateParking.of_start(0, FeeEnum.NotCharging),
        action_new=ActionParking.REJECT,
        reward_average=1.5,
        is_park=False,
        is_departing=False,
        is_terminal=False,
    )
    assert exp.delta_reward() == pytest.approx(-1.5)


def test_of_builds_from_state_action_step_return_and_running_average():
    s = StateParking.of_start(2, FeeEnum.Charging)
    a = ActionParking.ACCEPT
    state_new = StateParking.of(3, FeeEnum.NotCharging, 1)
    sr = StepReturnParking(state_new=state_new, is_park=True, is_departing=False, is_terminal=False, reward=7.0)
    action_new = ActionParking.REJECT
    reward_average = 1.0

    exp = ExperienceParking.of(s, a, sr, action_new, reward_average)

    assert exp.state == s
    assert exp.action == a
    assert exp.reward == pytest.approx(7.0)
    assert exp.state_new == state_new
    assert exp.action_new == action_new
    assert exp.reward_average == pytest.approx(1.0)
    assert exp.is_park is True
    assert exp.is_departing is False
    assert exp.is_terminal is False
    assert exp.delta_reward() == pytest.approx(6.0)
