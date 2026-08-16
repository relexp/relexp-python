"""The single entry point used by every runner: wires a zero-weight agent,
default environment, and the TRAINING start-state supplier (fixed at max
height, always falling -- speed clipped to ``[-spd_max, MAX_START_SPD]``).
"""
from __future__ import annotations

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.start_state_suppliers import StartStateSupplierRandomAndClipped
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.trainer_params_factory import of as trainer_params_of

MAX_START_SPD = -2.0


def produce(ep: LunarParameters, step_horizon: int, n_episodes: int) -> TrainerDependencies:
    ap = new_default_agent_params(ep)
    tp = trainer_params_of(step_horizon, n_episodes)
    return TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.of(ep),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomAndClipped.create(
            ep, (ep.y_max, ep.y_max), (-ep.spd_max, MAX_START_SPD)),
    )
