"""Pure value/TD-target arithmetic shared by every one-step TD agent.

Java reference: core.foundation.gadget.training.ValueCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\ValueCalculator.java)

    calculateSingleStepValue(reward, discount, valueNext) = reward + discount*valueNext
    calculateManyStepsValue(sumRewards, discountPowN, valueFuture) = sumRewards + discountPowN*valueFuture
    calculateAdvantage(valueFuture, valuePresent) = valueFuture - valuePresent
    calculateTemporalDifferenceError(reward, discount, valueNext, valuePresent)
        = calculateSingleStepValue(reward, discount, valueNext) - valuePresent
    calculateTargetValue(isTerminal, reward, qNextMax, discount)
        = isTerminal ? reward : calculateSingleStepValue(reward, discount, qNextMax)

Pure static/stateless functions in Java (``@UtilityClass``); translated as
free functions, per this module's existing precedent
(src/core/gadget/training/train_data.py). This is a genuine shared
dependency, not chapter-4-local: both ``AgentQLearningGrid`` and
``AgentSarsaGrid`` call ``calculate_target_value`` directly
(ch4-analysis.md section 4).

``calculate_target_value`` is the function distinguishing correct
Q-Learning/Sarsa target computation from common translation bugs: reward
must be added AFTER discounting the bootstrapped value, and terminal
transitions must short-circuit to the bare reward (no bootstrap term at
all, not even multiplied by zero).
"""
from __future__ import annotations


def calculate_single_step_value(reward: float, discount_factor: float, value_state_next: float) -> float:
    return reward + discount_factor * value_state_next


def calculate_many_steps_value(sum_rewards: float, discount_factor_pow_n: float, value_state_future: float) -> float:
    return sum_rewards + discount_factor_pow_n * value_state_future


def calculate_advantage(value_state_future: float, value_state_present: float) -> float:
    return value_state_future - value_state_present


def calculate_temporal_difference_error(reward: float, discount_factor: float,
                                         value_state_next: float, value_state_present: float) -> float:
    return calculate_single_step_value(reward, discount_factor, value_state_next) - value_state_present


def calculate_target_value(is_transition_to_terminal: bool, reward: float,
                            q_next_max: float, discount_factor: float) -> float:
    return (reward if is_transition_to_terminal
            else calculate_single_step_value(reward, discount_factor, q_next_max))
