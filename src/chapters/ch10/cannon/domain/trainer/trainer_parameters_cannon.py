"""Cannon training hyperparameters: the gradient-calculator's smallest
denominator floor, episode count, and a start/end learning rate that
decays logarithmically over training.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerParametersCannon:
    denom_min_grad_log: float
    n_episodes: int
    learning_rate_start: float
    learning_rate_end: float
