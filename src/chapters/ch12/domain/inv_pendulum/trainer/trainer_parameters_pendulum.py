"""Hyperparameters for ``TrainerPendulum``.

``min_max_reward`` is carried for structural parity with Java but is never
read by any production code path in this chapter -- vestigial, only ever
set by ``create_for_trainer_test``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerParameters:
    learning_rate_start_end: tuple[float, float]
    discount_factor: float
    n_episodes: int
    prob_random_action_start_end: tuple[float, float]
    episodes_between_target_updates: int
    size_mini_batch: int
    size_mini_batch_nominal: int  # for mini_batch_dependant_learning_rate()
    max_size_replay_buffer: int
    min_max_reward: tuple[float, float] | None = None
