"""Factory for Treasure Hunt agent parameters.

``produce_low_exp_high_default_value`` is provided for completeness but
is not used by the runner's trained variants.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.core.gridrl.agent_grid_parameters import AgentGridParameters


def produce_base() -> AgentGridParameters:
    return AgentGridParameters(
        environment_name=EnvironmentTreasure.NAME,
        default_value_state_action=0.0,
        discount_factor=1.0,
        td_max=float("inf"),
    )


def produce_low_exp_high_default_value() -> AgentGridParameters:
    return dataclasses.replace(produce_base(), default_value_state_action=10.0)
