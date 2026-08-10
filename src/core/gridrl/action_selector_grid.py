"""Epsilon-greedy action selection over a grid state-action memory.

Ties among best-valued actions are broken by the informer's declared
action order, not randomly.
"""
from __future__ import annotations

import random

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid


class ActionSelectorGrid:
    def __init__(self, informer: InformerGridParamsI) -> None:
        self.informer = informer

    @staticmethod
    def of(informer_params: InformerGridParamsI) -> "ActionSelectorGrid":
        return ActionSelectorGrid(informer_params)

    def choose_action_epsilon_greedy(self, state: StateGrid, prob_random: float,
                                      memory: StateActionMemoryGrid) -> ActionGrid:
        return (self._choose_action_random() if random.random() < prob_random
                else self._choose_action_with_max_value(state, memory))

    def _choose_action_random(self) -> ActionGrid:
        valid_actions = self.informer.get_valid_actions()
        return random.choice(valid_actions)

    def _choose_action_with_max_value(self, state: StateGrid, memory: StateActionMemoryGrid) -> ActionGrid:
        max_value = memory.get_value_of_best_action(state)
        action_value_map = memory.read_action_values_in_state(state)
        for action in self.informer.get_valid_actions():
            if action_value_map[action] == max_value:
                return action
        raise RuntimeError("No best action found")
