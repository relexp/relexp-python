"""Epsilon-style dice policy: with probability
``settings.prob_random_action`` picks a uniformly random action, else
picks whichever of throw/stop has the higher memorized value (an exact
tie goes to stop).

The shipped ``DiceDependenciesFactory`` configuration uses
``prob_random_action=1.0``, which makes the greedy branch effectively
unreachable since ``random.random()`` never returns exactly 1.0 -- see
ch5-conversion-notes.md. Preserved as-is; not "fixed" into a genuinely
epsilon-greedy policy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import StateActionMemoryDice
from src.chapters.ch5.implem.dice.state_dice import StateDice


@dataclass
class PolicyDice:
    memory: StateActionMemoryDice
    settings: EvaluatorSettings

    @staticmethod
    def of(memory: StateActionMemoryDice, settings: EvaluatorSettings) -> "PolicyDice":
        return PolicyDice(memory, settings)

    def choose_action(self, state: StateDice) -> ActionDice:
        return ActionDice.random() if self._is_random_action() else self._get_best_action(state)

    def _is_random_action(self) -> bool:
        return random.random() < self.settings.prob_random_action

    def _get_best_action(self, state: StateDice) -> ActionDice:
        value_throw = self.memory.read(state, ActionDice.T)
        value_stop = self.memory.read(state, ActionDice.S)
        return ActionDice.T if value_throw > value_stop else ActionDice.S
