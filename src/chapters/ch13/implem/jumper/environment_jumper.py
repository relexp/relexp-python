"""The jumper "climb while moving forward" environment. Ground-level
special case: once at ``height == 0`` and ``x_pos > 0``, the next state
IGNORES the chosen action entirely and just walks forward at height 0 --
that is not itself a failure (only ``height > 0`` with action ``N`` is).
Coin reward and the fail penalty combine ADDITIVELY, not exclusively: a
fail step can still land on a coin cell.
"""
from __future__ import annotations

from src.chapters.ch13.domain.environment.step_return import StepReturn
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.jumper_parameters import JumperParameters
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper


class EnvironmentJumper:
    def __init__(self, parameters: JumperParameters):
        self.parameters = parameters

    @staticmethod
    def of(parameters: JumperParameters) -> "EnvironmentJumper":
        return EnvironmentJumper(parameters)

    def step(self, state: StateJumper, action: ActionJumper) -> StepReturn[StateJumper]:
        new_state = self._next_state(state, action)
        is_fail = self._is_fail(state, action)
        is_terminal = self._is_terminal_state(new_state, is_fail)
        reward = self._calc_reward(is_fail, new_state)
        return StepReturn(new_state, is_terminal, is_fail, reward)

    def _next_state(self, state: StateJumper, action: ActionJumper) -> StateJumper:
        if state.height == 0 and state.x_pos > 0:
            return state.create_next_same_height()
        return state.create_next(action)

    def _is_fail(self, state: StateJumper, action: ActionJumper) -> bool:
        return state.height > 0 and action == ActionJumper.N

    def _is_terminal_state(self, new_state: StateJumper, is_fail: bool) -> bool:
        return new_state.x_pos == self.parameters.max_pos or is_fail

    def _calc_reward(self, is_fail: bool, new_state: StateJumper) -> float:
        reward_coin = (self.parameters.reward_coin if new_state in self.parameters.pos_with_coins
                        else self.parameters.reward_not_coin)
        reward_fail = self.parameters.reward_fail if is_fail else 0.0
        return reward_coin + reward_fail
