"""Gaussian-policy cannon agent: samples a firing angle from
``Normal(mean, std)``, updates memory by gradient-clip -> memory update ->
memory-value clip, in that exact order, on every call.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.agent.agent_parameters_cannon import AgentParametersCannon
from src.chapters.ch10.cannon.domain.agent.memory_cannon import MemoryCannon
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gadget.normal_distribution.normal_sampler import NormalSampler
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


@dataclass
class AgentCannon:
    memory: MemoryCannon
    parameters: AgentParametersCannon

    @staticmethod
    def of(parameters: AgentParametersCannon) -> "AgentCannon":
        return AgentCannon(MemoryCannon.of(parameters), parameters)

    def choose_action(self) -> float:
        return NormalSampler.of(self.memory.mean(), self.memory.std()).generate_sample()

    def update_memory(self, learning_rate: float, return_at_t: float, grad_log: GradientMeanAndLogStd) -> None:
        grad_clipped = grad_log.clip(self.parameters.gradz_mean_max, self.parameters.gradz_std_max)
        self.memory.add(grad_clipped, learning_rate * return_at_t)
        self.memory.clip()

    def mean_and_std(self) -> MeanAndStd:
        return MeanAndStd.of(self.memory.mean(), self.memory.std())
