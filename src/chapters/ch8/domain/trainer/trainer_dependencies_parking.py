"""Bundles the trained components (agent, environment) with the three
step-indexed ``LogarithmicDecay`` schedules ``TrainerParking``'s loop
reads each step: exploration probability, action-value learning rate, and
the average-reward learning rate. All three normally share
``time_end == env_params.max_steps`` (built by ``trainer_dep_factory``).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.agent.agent_parking import AgentParking
from src.chapters.ch8.domain.environment.environment_parking import EnvironmentParking
from src.chapters.ch8.domain.environment.start_state_supplier import StartStateSupplier
from src.chapters.ch8.domain.trainer.trainer_parameters_parking import TrainerParametersParking
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


@dataclass
class TrainerDependenciesParking:
    agent: AgentParking
    environment: EnvironmentParking
    trainer_parameters: TrainerParametersParking | None
    start_state_supplier: StartStateSupplier
    prob_random_decay: LogarithmicDecay
    learning_rate_decay: LogarithmicDecay
    learning_rate_reward_decay: LogarithmicDecay

    def prob_random(self, step: int) -> float:
        return self.prob_random_decay.calc_out(step)

    def learning_rate(self, step: int) -> float:
        return self.learning_rate_decay.calc_out(step)

    def learning_rate_avg_reward(self, step: int) -> float:
        return self.learning_rate_reward_decay.calc_out(step)
