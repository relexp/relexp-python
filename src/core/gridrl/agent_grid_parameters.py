"""Parameters for an agent in a grid environment.

``td_max`` is the TD-error clipping threshold used by
``StateActionMemoryGrid.fit``; ``float("inf")`` disables clipping.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentGridParameters:
    environment_name: str
    default_value_state_action: float
    discount_factor: float
    td_max: float
