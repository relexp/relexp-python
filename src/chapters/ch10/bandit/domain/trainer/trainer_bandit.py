"""Trains a bandit agent with the single-step discrete-action
policy-gradient rule ``theta += alpha * G(t) * grad_log(pi(a|s,theta))``.

Each episode is exactly one experience (``t == 0``, enforced explicitly);
probabilities and grad-log are computed from the memory as it stood
BEFORE that episode's update, then used both to update memory and to
record that episode's measures.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.trainer.episode_generator_bandit import EpisodeGeneratorBandit
from src.chapters.ch10.bandit.domain.trainer.experience_bandit import ExperienceBandit
from src.chapters.ch10.bandit.domain.trainer.recorder_bandit import RecorderBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_dependencies_bandit import (
    TrainerDependenciesBandit,
)
from src.chapters.ch10.plotting.measures_bandit import MeasuresBandit


@dataclass
class TrainerBandit:
    dependencies: TrainerDependenciesBandit
    recorder: RecorderBandit

    @staticmethod
    def of(dependencies: TrainerDependenciesBandit) -> "TrainerBandit":
        return TrainerBandit(dependencies, RecorderBandit.empty())

    def train(self) -> None:
        d = self.dependencies
        generator = EpisodeGeneratorBandit.of(d)
        self.recorder.clear()
        for _ in range(d.n_episodes()):
            experiences = generator.generate()
            for experience in experiences:  # looping through the single experience
                t = experiences.index(experience)
                return_at_t = self._get_return_at_time(experiences, t)
                probs = d.action_probabilities()
                lr = d.learning_rate()
                grad_log = d.calculate_grad_log(experience, probs)
                d.update_agent_memory(lr, return_at_t, grad_log)
                self._add_recording(experiences, grad_log, probs)

    @staticmethod
    def _get_return_at_time(experiences: list[ExperienceBandit], t: int) -> float:
        if t != 0:
            raise ValueError("calculateReturnAtT only works for t=0")
        return experiences[t].step_return.reward

    def _add_recording(
            self,
            experiences: list[ExperienceBandit],
            grad_log: list[float],
            prob_array: list[float],
    ) -> None:
        measures = MeasuresBandit.get_measures(experiences, grad_log, prob_array)
        self.recorder.add(measures)
