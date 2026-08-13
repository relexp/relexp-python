"""``for_test()``: discounted (gamma=0.99) agent parameters used only by
fast unit tests. ``for_running()``: undiscounted (gamma=1.0), which is
required for the differential-Sarsa average-reward identity to be exact.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch8.domain.agent.agent_parking_parameters import AgentParkingParameters


def for_test() -> AgentParkingParameters:
    return AgentParkingParameters(td_max=1.0, default_value_state_action=0.0, gamma=0.99)


def for_running() -> AgentParkingParameters:
    return dataclasses.replace(for_test(), td_max=100.0, gamma=1.0)
