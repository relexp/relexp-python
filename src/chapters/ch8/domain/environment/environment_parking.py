"""Parking-lot transition model: an arrival occurs with probability
``prob_arriving`` and is accepted iff a spot is free AND the action is
ACCEPT; a departure occurs INDEPENDENTLY with probability
``prob_departing`` (both are evaluated every step, not mutually
exclusive). The reward uses the fee attached to the PRE-transition state
(decided when that customer arrived, not the freshly redrawn fee for the
next arrival), and ``is_terminal`` is computed from the PRE-transition
state's step count -- so a full run performs ``max_steps + 1`` steps, not
``max_steps``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.domain.environment.step_return_parking import StepReturnParking


@dataclass
class EnvironmentParking:
    parameters: ParkingParameters

    @staticmethod
    def of(parameters: ParkingParameters) -> "EnvironmentParking":
        return EnvironmentParking(parameters)

    def step(self, state: StateParking, action: ActionParking) -> StepReturnParking:
        state_new, is_park, is_departing = self._get_state_new(state, action)
        is_terminal = self.parameters.is_max_steps_exceeded(state)
        reward = self._get_reward(state, is_park)
        return StepReturnParking(
            state_new=state_new, is_park=is_park, is_departing=is_departing,
            is_terminal=is_terminal, reward=reward)

    def _get_state_new(self, state: StateParking, action: ActionParking) -> tuple[StateParking, bool, bool]:
        n_occupied = state.n_occupied
        is_arriving = self.parameters.is_arriving()
        is_park = self._is_arriving_and_parking_accepted(action, n_occupied, is_arriving)
        n_occupied_new = self._increase_if_park(n_occupied, is_park)
        is_departing = self.parameters.is_departing()
        n_occupied_new = self._decrease_if_departing(n_occupied_new, is_departing)
        fee = FeeEnum.random() if is_arriving else state.fee
        n_steps_new = state.n_steps + 1
        return StateParking.of(n_occupied_new, fee, n_steps_new), is_park, is_departing

    def _is_arriving_and_parking_accepted(self, action: ActionParking, n_occupied: int, is_arriving: bool) -> bool:
        is_available = n_occupied < self.parameters.n_spots
        is_accept = action == ActionParking.ACCEPT
        return is_arriving and is_available and is_accept

    def _increase_if_park(self, n_occupied: int, is_park: bool) -> int:
        return min(self.parameters.n_spots, n_occupied + 1 if is_park else n_occupied)

    def _decrease_if_departing(self, n_occupied: int, is_departing: bool) -> int:
        return max(0, n_occupied - 1 if is_departing else n_occupied)

    def _get_reward(self, state: StateParking, is_park: bool) -> float:
        return state.fee.fee_value(self.parameters) if is_park else 0.0
