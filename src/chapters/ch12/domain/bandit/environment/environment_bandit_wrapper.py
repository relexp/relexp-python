"""Thin adapter over chapter 10's two-armed bandit environment: converts
between an integer action index and chapter 10's ``ActionBandit``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.environment_bandit import EnvironmentBandit
from src.chapters.ch10.bandit.domain.environment.environment_parameters_bandit import EnvironmentParametersBandit


@dataclass
class EnvironmentBanditWrapper:
    environment: EnvironmentBandit

    @staticmethod
    def of(params: EnvironmentParametersBandit) -> "EnvironmentBanditWrapper":
        return EnvironmentBanditWrapper(EnvironmentBandit.of(params))

    def step(self, action: int) -> float:
        action_bandit = ActionBandit.from_index(action)
        sr = self.environment.step(action_bandit)
        return float(sr.reward)
