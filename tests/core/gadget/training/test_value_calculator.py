"""Tests for the new ``core.foundation.gadget.training.ValueCalculator``.

Java reference: core.foundation.gadget.training.ValueCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\ValueCalculator.java)

Pure static functions, no state:

    calculateSingleStepValue(reward, discount, valueNext) = reward + discount*valueNext
    calculateManyStepsValue(sumRewards, discountPowN, valueFuture) = sumRewards + discountPowN*valueFuture
    calculateAdvantage(valueFuture, valuePresent) = valueFuture - valuePresent
    calculateTemporalDifferenceError(reward, discount, valueNext, valuePresent)
        = calculateSingleStepValue(reward, discount, valueNext) - valuePresent
    calculateTargetValue(isTerminal, reward, qNextMax, discount)
        = isTerminal ? reward : calculateSingleStepValue(reward, discount, qNextMax)

Per ch4-analysis.md section 4: this is a genuine shared dependency (both
``AgentQLearningGrid.calculateValueTarget`` and
``AgentSarsaGrid.calculateValueTarget`` call
``ValueCalculator.calculateTargetValue`` directly), not chapter-4-local --
translated as free functions in ``src/core/gadget/training/value_calculator.py``
(chapter 2 already established this module path, see
src/core/gadget/training/train_data.py). No direct Java test exists;
added per this agent's spec ("Q-value updates... wrong discount-factor
placement... wrong reward timing").

``calculate_target_value`` is THE function distinguishing correct
Q-Learning/Sarsa target computation from common translation bugs: reward
must be added AFTER discounting the bootstrapped value, and terminal
transitions must short-circuit to the bare reward (no bootstrap term at
all, not even multiplied by zero).
"""
import pytest

from src.core.gadget.training.value_calculator import (
    calculate_advantage,
    calculate_many_steps_value,
    calculate_single_step_value,
    calculate_target_value,
    calculate_temporal_difference_error,
)


def test_calculate_single_step_value_adds_reward_after_discounting_next_value():
    # reward=1.0, discount=0.5, value_next=10.0 -> 1.0 + 0.5*10.0 = 6.0
    assert calculate_single_step_value(1.0, 0.5, 10.0) == pytest.approx(6.0)


def test_calculate_single_step_value_discount_does_not_scale_the_reward():
    """Catches `discount * (reward + valueNext)` -- a plausible
    mis-parenthesization bug."""
    assert calculate_single_step_value(reward=100.0, discount_factor=0.0, value_state_next=5.0) == pytest.approx(100.0)


def test_calculate_many_steps_value_uses_discount_pow_n_not_discount():
    # sum_rewards=2.0, discount_pow_n=0.25, value_future=8.0 -> 2.0 + 0.25*8.0 = 4.0
    assert calculate_many_steps_value(2.0, 0.25, 8.0) == pytest.approx(4.0)


def test_calculate_advantage_is_future_minus_present():
    assert calculate_advantage(value_state_future=10.0, value_state_present=4.0) == pytest.approx(6.0)


def test_calculate_temporal_difference_error_matches_single_step_value_minus_present():
    # single_step_value(1.0, 0.9, 10.0) = 1.0 + 9.0 = 10.0; minus present(3.0) = 7.0
    err = calculate_temporal_difference_error(
        reward=1.0, discount_factor=0.9, value_state_next=10.0, value_state_present=3.0)
    assert err == pytest.approx(7.0)


def test_calculate_target_value_terminal_transition_returns_bare_reward():
    """Terminal transitions must short-circuit to the reward alone -- the
    bootstrap term (qNextMax) must play NO role, even if it is nonzero."""
    target = calculate_target_value(
        is_transition_to_terminal=True, reward=10.0, q_next_max=999.0, discount_factor=1.0)
    assert target == pytest.approx(10.0)


def test_calculate_target_value_non_terminal_bootstraps_off_q_next_max():
    target = calculate_target_value(
        is_transition_to_terminal=False, reward=-1.0, q_next_max=5.0, discount_factor=1.0)
    assert target == pytest.approx(4.0)  # -1 + 1.0*5.0


def test_calculate_target_value_discount_scales_only_the_bootstrap_term():
    target = calculate_target_value(
        is_transition_to_terminal=False, reward=2.0, q_next_max=10.0, discount_factor=0.5)
    assert target == pytest.approx(7.0)  # 2.0 + 0.5*10.0, not 0.5*(2.0+10.0)
