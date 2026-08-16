"""Training-loop hyperparameters: episode length/count, discount factor,
n-step horizon, and learning rates for the actor/critic RBF fits.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerParameters:
    n_steps_max: int
    n_episodes: int
    gamma: float
    n_steps_horizon: int
    learning_rate_critic: float
    learning_rate_actor: float
    n_fits: int

    def gamma_pow_n(self) -> float:
        return self.gamma ** self.n_steps_horizon
