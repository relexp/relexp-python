"""Generates a bandit episode: always exactly one experience (choose an
action, step the environment) -- bandit episodes are single-step, not a
general multi-step rollout.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.trainer.experience_bandit import ExperienceBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_dependencies_bandit import (
    TrainerDependenciesBandit,
)


@dataclass
class EpisodeGeneratorBandit:
    dependencies: TrainerDependenciesBandit

    @staticmethod
    def of(dependencies: TrainerDependenciesBandit) -> "EpisodeGeneratorBandit":
        return EpisodeGeneratorBandit(dependencies)

    def generate(self) -> list[ExperienceBandit]:
        action = self.dependencies.choose_action()
        step_return = self.dependencies.step(action)
        return [ExperienceBandit.of(action, step_return)]
