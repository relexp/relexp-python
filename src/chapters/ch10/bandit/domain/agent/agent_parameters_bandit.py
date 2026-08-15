"""Initialization parameters for a bandit agent's softmax policy memory."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentParametersBandit:
    z_array_init: list[float]

    @staticmethod
    def of(z_array_init: list[float]) -> "AgentParametersBandit":
        return AgentParametersBandit(z_array_init)
