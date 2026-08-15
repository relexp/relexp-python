"""Generates a cannon episode: always exactly one experience (choose a
firing angle, step the environment) -- cannon episodes are single-step,
not a general multi-step rollout.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.trainer.experience_cannon import ExperienceCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_dependencies_cannon import (
    TrainerDependenciesCannon,
)


@dataclass
class EpisodeGeneratorCannon:
    dependencies: TrainerDependenciesCannon

    @staticmethod
    def of(dependencies: TrainerDependenciesCannon) -> "EpisodeGeneratorCannon":
        return EpisodeGeneratorCannon(dependencies)

    def generate(self) -> list[ExperienceCannon]:
        action = self.dependencies.choose_action()
        step_return = self.dependencies.step(action)
        return [ExperienceCannon.of(action, step_return)]
