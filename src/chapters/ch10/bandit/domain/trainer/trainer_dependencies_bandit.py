"""Bundles the bandit agent, environment, and training parameters, with
convenience delegating methods used by ``TrainerBandit``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.agent.agent_bandit import AgentBandit
from src.chapters.ch10.bandit.domain.agent.memory_bandit import MemoryBandit
from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.environment_bandit import EnvironmentBandit
from src.chapters.ch10.bandit.domain.environment.step_return_bandit import StepReturnBandit
from src.chapters.ch10.bandit.domain.trainer.experience_bandit import ExperienceBandit
from src.chapters.ch10.bandit.domain.trainer.grad_log_calculator_discrete_actions import calc
from src.chapters.ch10.bandit.domain.trainer.trainer_parameters_bandit import TrainerParametersBandit


@dataclass
class TrainerDependenciesBandit:
    agent: AgentBandit
    environment: EnvironmentBandit
    trainer_parameters: TrainerParametersBandit

    @staticmethod
    def of(
            agent: AgentBandit,
            environment: EnvironmentBandit,
            trainer_parameters: TrainerParametersBandit,
    ) -> "TrainerDependenciesBandit":
        return TrainerDependenciesBandit(agent, environment, trainer_parameters)

    def n_episodes(self) -> int:
        return self.trainer_parameters.n_episodes

    def choose_action(self) -> ActionBandit:
        return self.agent.choose_action()

    def step(self, action: ActionBandit) -> StepReturnBandit:
        return self.environment.step(action)

    def calculate_grad_log(self, experience: ExperienceBandit, probs: list[float]) -> list[float]:
        return calc(experience.action.index, probs)

    def update_agent_memory(self, learning_rate: float, return_at_t: float, grad_log: list[float]) -> None:
        self.agent.update_memory(learning_rate, return_at_t, grad_log)

    def learning_rate(self) -> float:
        return self.trainer_parameters.learning_rate

    def action_probabilities(self) -> list[float]:
        return self.agent.action_probabilities()

    def get_memory(self) -> MemoryBandit:
        return self.agent.memory
