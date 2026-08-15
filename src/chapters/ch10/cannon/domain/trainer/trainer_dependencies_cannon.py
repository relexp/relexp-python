"""Bundles the cannon environment, agent, training parameters, the
decaying-learning-rate schedule, and the grad-log calculator, with
convenience delegating methods used by ``TrainerCannon``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.agent.agent_cannon import AgentCannon
from src.chapters.ch10.cannon.domain.agent.memory_cannon import MemoryCannon
from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
from src.chapters.ch10.cannon.domain.environment.step_return_cannon import StepReturnCannon
from src.chapters.ch10.cannon.domain.trainer.grad_log_calculator_continuous_action import (
    GradLogCalculatorContinuousAction,
)
from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


@dataclass
class TrainerDependenciesCannon:
    environment: EnvironmentCannon
    agent: AgentCannon
    parameters: TrainerParametersCannon
    learning_rate_decay: LogarithmicDecay
    grad_log_calculator: GradLogCalculatorContinuousAction

    @staticmethod
    def of(
            environment: EnvironmentCannon,
            agent: AgentCannon,
            tp: TrainerParametersCannon,
    ) -> "TrainerDependenciesCannon":
        rate_decay = LogarithmicDecay.of(tp.learning_rate_start, tp.learning_rate_end, tp.n_episodes)
        return TrainerDependenciesCannon(
            environment, agent, tp, rate_decay, GradLogCalculatorContinuousAction.of(tp))

    def choose_action(self) -> float:
        return self.agent.choose_action()

    def step(self, action: float) -> StepReturnCannon:
        return self.environment.step(action)

    def n_episodes(self) -> int:
        return self.parameters.n_episodes

    def learning_rate(self, episode: int) -> float:
        return self.learning_rate_decay.calc_out(episode)

    def calc_grad_log(self, action: float) -> GradientMeanAndLogStd:
        return self.grad_log_calculator.grad_log(action, self.agent.mean_and_std())

    def update_agent_memory(self, lr: float, v: float, grad_log: GradientMeanAndLogStd) -> None:
        self.agent.update_memory(lr, v, grad_log)

    def mean_and_std(self) -> MeanAndStd:
        return self.agent.mean_and_std()

    def agent_memory(self) -> MemoryCannon:
        return self.agent.memory
