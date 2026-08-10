"""Parameters for a one-step TD trainer in the grid-world domain.

Java reference: core.gridrl.TrainerGridParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\TrainerGridParameters.java)

    newDefault() = new TrainerGridParameters(
        "TBD", 100, 5000, 5, Pair.create(0.9, 0.1), Pair.create(0.1, 0.01), 1.0)

Java's two ``Pair<Double, Double>`` fields (learning-rate and
prob-random-action start/end) are translated as plain ``tuple[float,
float]`` (ch4-analysis.md section 4/9). Java's ``@With`` wither pattern
(used extensively by every chapter-4 factory, e.g.
``produceFewEpisodes().withNEpisodes(1000)``) is the idiomatic
``dataclasses.replace(...)`` in Python -- no bespoke wither methods are
added on the dataclass itself (CLAUDE.md: "avoid unnecessary Java-style
boilerplate").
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
