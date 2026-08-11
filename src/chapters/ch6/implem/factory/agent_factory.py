"""Builds each of the four ch6 multi-step agents with their agent parameters."""
from __future__ import annotations

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_splitting_parameters,
)
from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_treasure_parameters,
)
from src.chapters.ch6.implem.splitting.agent import (
    AgentGridMultiStepBestActionSplitting,
    AgentGridMultiStepLearnerPolicySplitting,
    AgentGridMultiStepRandomActionSplitting,
)
from src.chapters.ch6.implem.treasure.agent import AgentGridMultiStepTreasure
from src.core.gridrl.agent_grid_parameters import AgentGridParameters

_TD_MAX_SPLITTING = 10.0
_TD_MAX_TREASURE = 100.0


def create_splitting_best_action() -> AgentGridMultiStepBestActionSplitting:
    agent_parameters = AgentGridParameters(
        environment_name=EnvironmentSplittingPath.NAME,
        default_value_state_action=0.0, discount_factor=1.0, td_max=_TD_MAX_SPLITTING,
    )
    grid_parameters = produce_splitting_parameters()
    return AgentGridMultiStepBestActionSplitting.of(agent_parameters, grid_parameters)


def create_splitting_random_action() -> AgentGridMultiStepRandomActionSplitting:
    agent_parameters = AgentGridParameters(
        environment_name=EnvironmentSplittingPath.NAME,
        default_value_state_action=0.0, discount_factor=1.0, td_max=_TD_MAX_SPLITTING,
    )
    grid_parameters = produce_splitting_parameters()
    return AgentGridMultiStepRandomActionSplitting.of(agent_parameters, grid_parameters)


def learn_best_action_splitting(
        grid_parameters: EnvironmentParametersSplitting) -> AgentGridMultiStepLearnerPolicySplitting:
    agent_parameters = AgentGridParameters(
        environment_name=EnvironmentSplittingPath.NAME,
        default_value_state_action=0.0, discount_factor=1.0, td_max=_TD_MAX_SPLITTING,
    )
    return AgentGridMultiStepLearnerPolicySplitting.of(agent_parameters, grid_parameters)


def create_treasure() -> AgentGridMultiStepTreasure:
    agent_parameters = AgentGridParameters(
        environment_name=EnvironmentTreasure.NAME,
        default_value_state_action=0.0, discount_factor=1.0, td_max=_TD_MAX_TREASURE,
    )
    parameters = produce_treasure_parameters()
    return AgentGridMultiStepTreasure.of(agent_parameters, parameters)
