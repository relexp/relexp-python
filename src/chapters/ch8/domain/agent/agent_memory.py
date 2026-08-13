"""Tabular Q(state, action) value store with a default value for unseen
keys. ``fit()`` clips the applied update to +/- ``td_max`` but RETURNS the
unclipped TD error -- the trainer needs the unclipped value to update the
running average-reward estimate; only the write is clipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch8.domain.agent.agent_parking_parameters import AgentParkingParameters
from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.core.util.math_util import clip


@dataclass
class AgentMemory:
    agent_parameters: AgentParkingParameters
    values: dict[StateActionParking, float] = field(default_factory=dict)

    @staticmethod
    def of(agent_parameters: AgentParkingParameters) -> "AgentMemory":
        return AgentMemory(agent_parameters, {})

    def read_action_values(self, s: StateParking) -> dict[ActionParking, float]:
        return {a: self.read(StateActionParking.of(s, a)) for a in ActionParking.all_actions()}

    def value(self, s: StateParking) -> float:
        return max(self.read_action_values(s).values())

    def fit(self, sa: StateActionParking, value_tar: float, learning_rate: float) -> float:
        td_max = self.agent_parameters.td_max
        val_old = self.read(sa)
        err0 = value_tar - val_old
        clipped_error = clip(err0, -td_max, td_max)
        self.write(sa, val_old + learning_rate * clipped_error)
        return err0

    def write(self, sa: StateActionParking, value: float) -> None:
        self.values[sa] = value

    def read(self, sa: StateActionParking) -> float:
        return self.values.get(sa, self.agent_parameters.default_value_state_action)

    def get_number_of_fitted_state_actions(self) -> int:
        return len(self.values)
