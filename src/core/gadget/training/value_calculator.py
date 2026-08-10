"""Pure value/TD-target arithmetic shared by every one-step TD agent.

Terminal transitions short-circuit to the bare reward in
``calculate_target_value``; otherwise the reward is added after
discounting the bootstrapped value.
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
