"""Parameters for a one-step TD trainer in the grid-world domain.

Use ``dataclasses.replace`` to derive a modified copy of an instance.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainerGridParameters:
    environment_name: str
    n_steps_max: int
    n_episodes: int
    n_steps_horizon: int
    learning_rate_start_and_end: tuple[float, float]
    prob_random_action_start_and_end: tuple[float, float]
    penalty_action_correction: float

    @staticmethod
    def new_default() -> "TrainerGridParameters":
        return TrainerGridParameters(
            environment_name="TBD",
            n_steps_max=100,
            n_episodes=5000,
            n_steps_horizon=5,
            learning_rate_start_and_end=(0.9, 0.1),
            prob_random_action_start_and_end=(0.1, 0.01),
            penalty_action_correction=1.0,
        )
