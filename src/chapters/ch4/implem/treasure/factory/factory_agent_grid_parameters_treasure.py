"""Factory for Treasure Hunt agent parameters.

Java reference: chapters.ch4.implem.treasure.factory.FactoryAgentGridParametersTreasure
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\factory\\
 FactoryAgentGridParametersTreasure.java)

``produce_low_exp_high_default_value()`` exists for structural parity with
Java but is NOT wired into ``TreasureRunnerFactory``'s dependencies -- both
trained variants there use ``produce_base()`` (ch4-analysis.md section 6:
Treasure's "low/high exploration" naming refers to the trainer's
``prob_random`` schedule, not the agent's default Q-value).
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
