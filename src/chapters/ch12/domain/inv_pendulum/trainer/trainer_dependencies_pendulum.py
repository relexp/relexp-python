"""Bundles everything ``TrainerPendulum`` needs: the agent, environment,
trainer hyperparameters, start-state supplier, and the two
``LogarithmicDecay`` schedules (exploration probability, learning rate)
evaluated once per episode over ``[0, n_episodes]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import ActionAndItsValue
from src.chapters.ch12.domain.inv_pendulum.agent.agent_pendulum import AgentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.environment_pendulum import EnvironmentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.environment.step_return_pendulum import StepReturnPendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_parameters_pendulum import TrainerParameters
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


class StartStateSupplierI(Protocol):
    def get_start_state(self) -> StatePendulum: ...


@dataclass
class TrainerDependencies:
    agent: AgentPendulum
    environment: EnvironmentPendulum
    trainer_parameters: TrainerParameters
    start_state_supplier: StartStateSupplierI
    random_decay: LogarithmicDecay
    learning_decay: LogarithmicDecay

    @staticmethod
    def of(
            agent: AgentPendulum, environment: EnvironmentPendulum, trainer_parameters: TrainerParameters,
            start_state_supplier: StartStateSupplierI,
    ) -> "TrainerDependencies":
        tp = trainer_parameters
        return TrainerDependencies(
            agent, environment, tp, start_state_supplier,
            LogarithmicDecay.of(tp.prob_random_action_start_end[0], tp.prob_random_action_start_end[1], tp.n_episodes),
            LogarithmicDecay.of(tp.learning_rate_start_end[0], tp.learning_rate_start_end[1], tp.n_episodes),
        )

    def get_nof_episodes(self) -> int:
        return self.trainer_parameters.n_episodes

    def prob_random(self, ei: int) -> float:
        return self.random_decay.calc_out(ei)

    @property
    def episodes_between_target_updates(self) -> int:
        return self.trainer_parameters.episodes_between_target_updates

    def mini_batch_dependant_learning_rate(self, ei: int) -> float:
        if self.trainer_parameters.size_mini_batch <= 0:
            raise ValueError("size_mini_batch_nominal must be > 0")
        if self.trainer_parameters.n_episodes <= 0:
            raise ValueError("n_episodes must be > 0")
        return (self.learning_decay.calc_out(ei)
                * self.trainer_parameters.size_mini_batch / self.trainer_parameters.size_mini_batch_nominal)

    def step(self, s: StatePendulum, a: ActionPendulum) -> StepReturnPendulum:
        return self.environment.step(s, a)

    def n_steps_for_logging_success(self) -> int:
        return int(self.environment.parameters.max_steps() * 0.75)

    def fit_agent_memory(self, mini_batch: list, lr: float, targets: list[ActionAndItsValue]) -> None:
        if len(mini_batch) >= self.trainer_parameters.size_mini_batch:
            self.agent.fit([e.state for e in mini_batch], targets, lr)

    def maybe_copy_to_target_network(self, i: int) -> None:
        if i % self.episodes_between_target_updates == 0:
            self.agent.copy_params_to_target_net()

    def choose_action(self, s: StatePendulum, prob_random: float) -> ActionPendulum:
        return self.agent.choose_action(s, prob_random)
