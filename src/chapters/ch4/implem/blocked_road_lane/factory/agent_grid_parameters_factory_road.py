"""Factory for Blocked Road Lane agent parameters.

Java reference: chapters.ch4.implem.blocked_road_lane.factory.AgentGridParametersFactoryRoad
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\factory\\
 AgentGridParametersFactoryRoad.java)
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.core.gridrl.agent_grid_parameters import AgentGridParameters


def produce_base() -> AgentGridParameters:
    return AgentGridParameters(
        environment_name=EnvironmentRoad.NAME,
        default_value_state_action=0.0,
        discount_factor=1.0,
        td_max=float("inf"),  # no clipping
    )


def produce_disc_d9() -> AgentGridParameters:
    return dataclasses.replace(produce_base(), discount_factor=0.9)
