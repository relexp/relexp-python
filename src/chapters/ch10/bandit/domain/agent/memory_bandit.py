"""Mutable softmax-policy memory for the two-armed bandit: a length-2
``z_array`` updated in place, one element per action.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch10.bandit.domain.agent.agent_parameters_bandit import AgentParametersBandit


@dataclass
class MemoryBandit:
    z_array: list[float] = field(default_factory=list)

    @staticmethod
    def of(parameters: AgentParametersBandit) -> "MemoryBandit":
        return MemoryBandit(list(parameters.z_array_init))

    def get_memory_parameters(self) -> list[float]:
        return self.z_array

    def add(self, dz: list[float]) -> None:
        if len(dz) != len(self.z_array):
            raise ValueError("dz.length != z_array.length")
        for i in range(len(self.z_array)):
            self.z_array[i] += dz[i]
