"""Turns one step's precomputed ``MultiStepResult`` into the
``(data_critic, data_mean, data_std)`` error triples used to fit the
critic and actor.

*** INTENTIONAL: the critic's fit error is the CLIPPED ADVANTAGE itself
(already computed at generation time), not a freshly recomputed
``value_target - read_critic(state)``. *** Because the trainer fits steps
incrementally within an episode (each step's fit can move the critic
before the next step is processed), these two quantities can genuinely
diverge partway through an episode -- the stale, precomputed advantage is
what must be reused, by design; do not "fix" this into a fresh read.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.trainer.multi_step_result import MultiStepResult
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.core.gadget.training.train_data_err import TrainDataErr


@dataclass(frozen=True)
class DataContainer:
    data_critic: TrainDataErr
    data_mean: TrainDataErr
    data_std: TrainDataErr

    @staticmethod
    def empty() -> "DataContainer":
        return DataContainer(TrainDataErr.empty(), TrainDataErr.empty(), TrainDataErr.empty())


@dataclass(frozen=True)
class TrainingDataCreator:
    dependencies: TrainerDependencies

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "TrainingDataCreator":
        return TrainingDataCreator(dependencies)

    def create(self, results: list[MultiStepResult], step: int) -> DataContainer:
        data = DataContainer.empty()
        agent = self.dependencies.agent
        ap = agent.agent_parameters
        result = results[step]
        adv = ap.clip_advantage(result.advantage)
        state = result.state
        grad = agent.gradient_mean_and_log_std(state, result.action)
        grad = grad.clip(ap.grad_mean_max, ap.grad_std_max)
        in_ = as_input(state)
        data.data_mean.add_list_in(in_, grad.mean * adv)
        data.data_std.add_list_in(in_, grad.std * adv)
        data.data_critic.add_list_in(in_, adv)
        return data
