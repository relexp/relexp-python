"""Agent hyperparameters: TD-error clip bound, default Q-value for unseen
state-actions, and the discount factor gamma. ``for_running()``'s
gamma=1.0 (undiscounted) is what makes the differential-Sarsa TD target
mathematically exact for the average-reward formulation (Sutton & Barto
section 10.3); ``for_test()``'s gamma=0.99 is a discounted variant used
only by fast unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentParkingParameters:
    td_max: float
    default_value_state_action: float
    gamma: float
