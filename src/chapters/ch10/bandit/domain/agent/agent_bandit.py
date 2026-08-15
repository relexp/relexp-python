"""Softmax-policy bandit agent: samples LEFT/RIGHT from
``softmax(z_array)`` and updates memory with the discrete-action
policy-gradient rule ``theta += alpha * G(t) * grad_log(pi(a|s,theta))``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.agent.agent_parameters_bandit import AgentParametersBandit
from src.chapters.ch10.bandit.domain.agent.memory_bandit import MemoryBandit
from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.core.gadget.math.softmax import softmax


@dataclass
class AgentBandit:
    memory: MemoryBandit

    @staticmethod
    def of(parameters: AgentParametersBandit) -> "AgentBandit":
        return AgentBandit(MemoryBandit.of(parameters))

    def choose_action(self) -> ActionBandit:
        index_action = (
            ActionBandit.LEFT.index
            if random.random() < self.action_probabilities()[0]
            else ActionBandit.RIGHT.index
        )
        return ActionBandit.from_index(index_action)

    def update_memory(self, learning_rate: float, return_at_t: float, grad_log: list[float]) -> None:
        scale = learning_rate * return_at_t
        self.memory.add([g * scale for g in grad_log])

    def action_probabilities(self) -> list[float]:
        return softmax(self.memory.get_memory_parameters())
