"""Factory for Cliff Walk agent parameters.

Java reference: chapters.ch4.implem.cliff_walk.factory.AgentGridParametersFactoryCliff
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\factory\\
 AgentGridParametersFactoryCliff.java)

``sutton()`` is the book's Sutton-style variant: optimistic initial values
(``default_value_state_action=10``, to encourage exploring unvisited
state-actions) combined with TD-error clipping (``td_max=10``) -- the only
ch4 scenario/variant that clips (ch4-analysis.md section 6).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.core.gridrl.agent_grid_parameters import AgentGridParameters


def produce_base() -> AgentGridParameters:
    return AgentGridParameters(
        environment_name=EnvironmentCliff.NAME,
        default_value_state_action=0.0,
        discount_factor=1.0,
        td_max=float("inf"),  # no clipping
    )


def sutton() -> AgentGridParameters:
    return dataclasses.replace(produce_base(), default_value_state_action=10.0, td_max=10.0)
