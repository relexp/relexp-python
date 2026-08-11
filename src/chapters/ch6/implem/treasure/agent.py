"""Multi-step learning agent for the reused chapter-4 Treasure environment.

Structurally identical to ``AgentGridMultiStepLearnerPolicySplitting``
(epsilon-greedy selector + genuine per-(state, action) memory + Sarsa
n-step target), built from Treasure's environment parameters instead.
"""
from __future__ import annotations

from src.chapters.ch4.implem.treasure.core.environment_parameters_treasure import (
    EnvironmentParametersTreasure,
)
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.action_selector_grid import ActionSelectorGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid

_ZERO_PROBABILITY = 0.0


class AgentGridMultiStepTreasure:
    def __init__(self, memory: StateActionMemoryGrid, action_selector: ActionSelectorGrid) -> None:
        self.memory = memory
        self.action_selector = action_selector

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           env_params: EnvironmentParametersTreasure) -> "AgentGridMultiStepTreasure":
        informer = InformerTreasure.create(env_params)
        return AgentGridMultiStepTreasure(
            StateActionMemoryGrid.of(agent_parameters, informer), ActionSelectorGrid.of(informer))

    def get_memory(self) -> StateActionMemoryGrid:
        return self.memory

    def choose_action(self, s: StateGrid, prob_random: float) -> ActionGrid:
        return self.action_selector.choose_action_epsilon_greedy(s, prob_random, self.memory)

    def choose_action_no_exploration(self, s: StateGrid) -> ActionGrid:
        return self.choose_action(s, _ZERO_PROBABILITY)

    def fit(self, ms: MultiStepResultGrid, learning_rate: float) -> None:
        value_tar = self.calculate_value_target(ms)
        self.memory.fit(ms.state, ms.action, value_tar, learning_rate)

    def calculate_value_target(self, ms: MultiStepResultGrid) -> float:
        val_future_state = (self.memory.read(ms.state_future, ms.action_future)
                             if ms.is_state_future_present() else 0.0)
        return ms.sum_rewards + val_future_state

    def read(self, state_or_sa, action=None) -> float:
        if action is not None:
            return self.read(StateActionGrid.of(state_or_sa, action))
        if isinstance(state_or_sa, StateActionGrid):
            return self.memory.read(state_or_sa)
        best_action = self.choose_action_no_exploration(state_or_sa)
        return self.memory.read(StateActionGrid.of(state_or_sa, best_action))
