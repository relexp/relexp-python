"""Settings controlling the training loop: mini-batch/fit sizing, the
replay buffer's capacity, episode/step budgets, and the discount factor.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerSettings:
    size_mini_batch: int
    n_fits: int
    max_size_replay_buffer: int
    max_episodes: int
    max_steps_per_episode: int
    gamma: float
    is_show_logging: bool = False
