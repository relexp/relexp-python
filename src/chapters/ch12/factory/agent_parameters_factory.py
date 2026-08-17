"""Preset ``AgentParameters`` bundles."""
from __future__ import annotations

import dataclasses

from src.chapters.ch12.domain.inv_pendulum.agent.agent_parameters_pendulum import AgentParameters


def create_for_test() -> AgentParameters:
    return AgentParameters(
        n_inputs=2,
        n_hidden_layers=0,
        n_hidden_units=64,
        n_outputs=3,
        angle_max_magnitude=1.0,
        angular_speed_max_magnitude=2.0,
        value_min=-100.0,
        net_in_min=-1.0,
        net_in_max=1.0,
    )


def create_for_trainer_test() -> AgentParameters:
    return dataclasses.replace(create_for_test(), angular_speed_max_magnitude=8.0)


def create_for_trainer_running(n_hidden_layers: int, n_hidden_units: int) -> AgentParameters:
    return dataclasses.replace(
        create_for_trainer_test(), n_hidden_layers=n_hidden_layers, n_hidden_units=n_hidden_units)
