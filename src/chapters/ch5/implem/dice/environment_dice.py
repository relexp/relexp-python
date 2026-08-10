"""Chapter 5's push-your-luck dice environment: throwing adds a random
1-6 to the running sum and increments the throw count; stopping ends the
episode with the current sum as the reward.

Busting (sum > 8) resets the RESULTING state's sum to 0 -- and since the
reward reads that already-reset sum, a bust's reward is exactly 0.0, not
a negative penalty (the only "cost" of busting is the discarded
potential sum).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch5.domain.environment.environment_mc import StepReturnMc
from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.dice_parameters import DiceParameters
from src.chapters.ch5.implem.dice.state_dice import StateDice

NAME = "Dice"


@dataclass
class EnvironmentDice:
    parameters: DiceParameters

    @staticmethod
    def create() -> "EnvironmentDice":
        return EnvironmentDice(DiceParameters.create())

    def name(self) -> str:
        return NAME

    def step(self, state: StateDice, action: ActionDice) -> StepReturnMc:
        score = self._get_score(action)
        new_sum = state.sum + action.increase_in_sum(score)
        new_count = state.count + action.delta_count()
        is_fail = self.parameters.is_fail(StateDice.of(new_sum, new_count))
        new_state = StateDice.of(0, new_count) if is_fail else StateDice.of(new_sum, new_count)
        is_terminal = action.is_stop_throwing() or self.parameters.is_terminal_non_fail(new_state) or is_fail
        reward = float(new_state.sum) if is_terminal else 0.0
        return StepReturnMc.of(s_next=new_state, is_fail=is_fail, is_terminal=is_terminal, reward=reward)

    def _get_score(self, action: ActionDice) -> int:
        if action.is_stop_throwing():
            return 0
        return random.randint(self.parameters.min_score(), self.parameters.max_score())
