"""Trainer schedule bounds: ``(start, end)`` pairs fed into
``LogarithmicDecay`` for the action-value learning rate, the (more slowly
decaying) average-reward learning rate, and the exploration probability.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerParametersParking:
    learning_rate_action_value_start_end: tuple[float, float]
    learning_rate_reward_average_start_end: tuple[float, float]
    prob_random_action_start_end: tuple[float, float]
