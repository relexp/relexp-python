"""The Lunar Lander actor-critic agent: a Gaussian-policy actor (RBF mean
+ RBF log-std) and an RBF critic estimating state value.

``gradient_mean_and_log_std`` is a single call into the shared
``NormalDistributionGradientCalculator.gradient(action, mean, std)`` --
algebraically identical to Java's separate ``gradientMean``/
``gradientLogStd(..., logStd)`` calls since ``std == exp(logStd)`` -- so
no chapter-local ``MeanAndLogStd`` type is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch11.domain.agent.actor_memory_lunar import ActorMemoryLunar
from src.chapters.ch11.domain.agent.agent_parameters_lunar import AgentParameters
from src.chapters.ch11.domain.agent.critic_memory_lunar import CriticMemoryLunar
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_parameters_lunar import TrainerParameters
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gadget.normal_distribution.normal_sampler import NormalSampler
from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd
from src.core.nextlevelrl.gradient.normal_distribution_gradient_calculator import (
    NormalDistributionGradientCalculator,
)


@dataclass
class AgentLunar:
    agent_parameters: AgentParameters
    actor_memory: ActorMemoryLunar
    critic_memory: CriticMemoryLunar
    grad_calc: NormalDistributionGradientCalculator = field(
        default_factory=NormalDistributionGradientCalculator)

    @staticmethod
    def zero_weights(ap: AgentParameters, tp: TrainerParameters, ep: LunarParameters) -> "AgentLunar":
        actor_memory = ActorMemoryLunar.create(ap, tp, ep)
        critic_memory = CriticMemoryLunar.zero_weights(ap, tp, ep)
        return AgentLunar(ap, actor_memory, critic_memory)

    def choose_action(self, state: StateLunar) -> float:
        mean_and_std = self.read_actor(state)
        return NormalSampler.of(mean_and_std.mean, mean_and_std.std).generate_sample()

    def choose_action_no_exploration(self, state: StateLunar) -> float:
        mean_and_std = self.read_actor(state)
        return NormalSampler.of(mean_and_std.mean, 0.0).generate_sample()

    def fit_critic(self, data: TrainDataErr) -> None:
        self.critic_memory.fit(data)

    def fit_actor(self, data_mean: TrainDataErr, data_std: TrainDataErr) -> None:
        self._validate()
        self.actor_memory.fit(data_mean, data_std)

    def read_critic(self, state: StateLunar) -> float:
        return self.critic_memory.read(state)

    def read_actor(self, state: StateLunar) -> MeanAndStd:
        return self.actor_memory.actor_mean_and_std(state)

    def gradient_mean_and_log_std(self, state: StateLunar, action: float) -> GradientMeanAndLogStd:
        mean_and_std = self.read_actor(state)
        grad_mean, grad_log_std = self.grad_calc.gradient(action, mean_and_std.mean, mean_and_std.std)
        return GradientMeanAndLogStd.of(grad_mean, grad_log_std)

    def _validate(self) -> None:
        if self.actor_memory.memory_mean.n_kernels() != self.critic_memory.memory.n_kernels():
            raise ValueError("n_kernels must be the same")
