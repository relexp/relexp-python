"""Cannon agent memory: stores z-values ``(z_mean, z_std)`` where
``(mean, std) = (z_mean, exp(z_std))`` -- the log-std parameterization
keeps std positive and improves numerical stability near zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.agent.agent_parameters_cannon import AgentParametersCannon
from src.core.gadget.math.mean_and_std_memory_parameters import MeanAndStdMemoryParameters
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd
from src.core.util.math_util import clip


@dataclass
class MemoryCannon:
    memory_parameters: MeanAndStdMemoryParameters
    parameters: AgentParametersCannon

    @staticmethod
    def of(parameters: AgentParametersCannon) -> "MemoryCannon":
        return MemoryCannon(parameters.z_init(), parameters)

    def mean(self) -> float:
        return self.memory_parameters.z_mean

    def std(self) -> float:
        return math.exp(self.memory_parameters.z_std)

    def add(self, grad_log: GradientMeanAndLogStd, alpha_g: float) -> None:
        zm_new = self.memory_parameters.z_mean + grad_log.mean * alpha_g
        zs_new = self.memory_parameters.z_std + grad_log.std * alpha_g
        self.memory_parameters = MeanAndStdMemoryParameters.of(zm_new, zs_new)

    def clip(self) -> None:
        ms_min = self.parameters.mean_and_std_min
        ms_max = self.parameters.mean_and_std_max
        zm_new = clip(self.memory_parameters.z_mean, ms_min.mean, ms_max.mean)
        zs_new = clip(self.memory_parameters.z_std, self.parameters.min_z_std(), self.parameters.max_z_std())
        self.memory_parameters = MeanAndStdMemoryParameters.of(zm_new, zs_new)
