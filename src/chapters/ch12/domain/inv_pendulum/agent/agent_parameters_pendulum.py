"""Agent-memory sizing/normalization parameters.

``value_min`` is carried for structural parity with Java but is never
read by any production code path in this chapter -- see
``agent_pendulum.py``'s module docstring for the (deliberately preserved)
raw/unscaled Q-value output convention this implies.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentParameters:
    n_hidden_layers: int
    n_inputs: int
    n_hidden_units: int
    n_outputs: int
    angle_max_magnitude: float  # for net input normalization
    angular_speed_max_magnitude: float  # for net input normalization
    value_min: float  # unused, see module docstring
    net_in_min: float
    net_in_max: float
