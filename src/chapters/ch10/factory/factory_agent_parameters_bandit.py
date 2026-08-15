"""Preset initial softmax-policy memory parameters for the bandit agent."""
from __future__ import annotations

from src.chapters.ch10.bandit.domain.agent.agent_parameters_bandit import AgentParametersBandit


def high_left_probability() -> AgentParametersBandit:
    return _bandit(3.0, 1.0)


def equal_probability() -> AgentParametersBandit:
    return _bandit(1.0, 1.0)


def high_right_probability() -> AgentParametersBandit:
    return _bandit(1.0, 3.0)


def _bandit(z0: float, z1: float) -> AgentParametersBandit:
    return AgentParametersBandit.of([z0, z1])
