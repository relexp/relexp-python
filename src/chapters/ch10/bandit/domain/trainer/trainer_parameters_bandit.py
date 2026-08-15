"""Bandit training hyperparameters: episode count and a (constant)
learning rate -- unlike cannon, the bandit trainer has no learning-rate
decay.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerParametersBandit:
    n_episodes: int
    learning_rate: float
