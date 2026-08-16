"""Rolls out one episode by stepping the environment with agent-chosen
actions until terminal or ``n_steps_max`` is reached.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.core.gadget.cond.counter import Counter


@dataclass
class EpisodeCreator:
    dependencies: TrainerDependencies

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "EpisodeCreator":
        return EpisodeCreator(dependencies)

    def create(self) -> list[ExperienceLunar]:
        return self._get_experiences_with_flag(is_exploring=True)

    def create_not_exploring(self) -> list[ExperienceLunar]:
        return self._get_experiences_with_flag(is_exploring=False)

    def _get_experiences_with_flag(self, is_exploring: bool) -> list[ExperienceLunar]:
        experiences: list[ExperienceLunar] = []
        agent = self.dependencies.agent
        environment = self.dependencies.environment
        counter = Counter.of_max_count(self.dependencies.trainer_parameters.n_steps_max)
        sr = StepReturnLunar.of_not_fail_and_not_terminal()
        state = self.dependencies.start_state()
        while sr.is_not_terminal_and_nof_steps_not_exceeded(counter):
            action = agent.choose_action(state) if is_exploring else agent.choose_action_no_exploration(state)
            sr = environment.step(state, action)
            experiences.append(ExperienceLunar.of(state, action, sr))
            state = sr.state_new
            counter.increase()
        return experiences
