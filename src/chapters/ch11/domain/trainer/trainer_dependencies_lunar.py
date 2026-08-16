"""Bundles everything a trainer/evaluator needs: the agent, environment,
trainer hyperparameters, and the start-state supplier used to begin each
episode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_parameters_lunar import TrainerParameters


class StartStateSupplierI(Protocol):
    def get_start_state(self) -> StateLunar: ...


@dataclass
class TrainerDependencies:
    agent: AgentLunar
    environment: EnvironmentLunar
    trainer_parameters: TrainerParameters
    start_state_supplier: StartStateSupplierI

    def start_state(self) -> StateLunar:
        return self.start_state_supplier.get_start_state()

    def get_gamma(self) -> float:
        return self.trainer_parameters.gamma

    def get_nof_episodes(self) -> int:
        return self.trainer_parameters.n_episodes
