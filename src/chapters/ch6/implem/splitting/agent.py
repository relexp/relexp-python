"""Multi-step agents for the reused chapter-3 splitting-path environment.

``AgentGridMultiStepBestActionSplitting``/``RandomActionSplitting`` are
FIXED (rule-based) policies, not learning agents -- used only for state
PREDICTION (``TrainerStatePredictor``), never control. Both route every
``fit``/``read`` call through a fixed ``DUMMY_ACTION=E`` regardless of the
actual action involved, making the underlying state-action memory behave
as a plain state-VALUE memory. ``AgentGridMultiStepLearnerPolicySplitting``
is the chapter's one genuine learning agent for splitting: epsilon-greedy
selection plus a real per-(state, action) memory, with a Sarsa n-step
target that bootstraps off ``Q(s', a')`` -- the carried next action, not
the greedy action at ``s'``.
"""
from __future__ import annotations

import random

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.action_selector_grid import ActionSelectorGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid

DUMMY_ACTION = ActionGrid.E
DUMMY_PROB = 1.0
_ZERO_PROBABILITY = 0.0
_SPLIT_STATE = StateGrid.of(2, 1)


class AgentGridMultiStepBestActionSplitting:
    def __init__(self, memory: StateActionMemoryGrid) -> None:
        self.memory = memory

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           grid_parameters: EnvironmentParametersSplitting) -> "AgentGridMultiStepBestActionSplitting":
        informer = InformerSplitting.create(grid_parameters)
        return AgentGridMultiStepBestActionSplitting(StateActionMemoryGrid.of(agent_parameters, informer))

    def get_memory(self) -> StateActionMemoryGrid:
        return self.memory

    def choose_action(self, s: StateGrid, prob_random: float) -> ActionGrid:
        return ActionGrid.N if s == _SPLIT_STATE else ActionGrid.E

    def choose_action_no_exploration(self, s: StateGrid) -> ActionGrid:
        return self.choose_action(s, DUMMY_PROB)

    def fit(self, ms: MultiStepResultGrid, learning_rate: float) -> None:
        value_tar = self.calculate_value_target(ms)
        self.memory.fit(ms.state, DUMMY_ACTION, value_tar, learning_rate)

    def calculate_value_target(self, ms: MultiStepResultGrid) -> float:
        val_future_state = self.read(ms.state_future) if ms.is_state_future_present() else 0.0
        return ms.sum_rewards + val_future_state

    def read(self, state_or_sa, action=None) -> float:
        """Every overload collapses to a read through the fixed DUMMY_ACTION
        key -- any ``action`` argument passed in is ignored entirely."""
        state = state_or_sa.state if isinstance(state_or_sa, StateActionGrid) else state_or_sa
        return self.memory.read(StateActionGrid.of(state, DUMMY_ACTION))


class AgentGridMultiStepRandomActionSplitting(AgentGridMultiStepBestActionSplitting):
    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           grid_parameters: EnvironmentParametersSplitting) -> "AgentGridMultiStepRandomActionSplitting":
        informer = InformerSplitting.create(grid_parameters)
        return AgentGridMultiStepRandomActionSplitting(StateActionMemoryGrid.of(agent_parameters, informer))

    def choose_action(self, s: StateGrid, prob_random: float) -> ActionGrid:
        if s == _SPLIT_STATE:
            return ActionGrid.N if random.random() < 0.5 else ActionGrid.S
        return ActionGrid.E


class AgentGridMultiStepLearnerPolicySplitting:
    def __init__(self, memory: StateActionMemoryGrid, action_selector: ActionSelectorGrid) -> None:
        self.memory = memory
        self.action_selector = action_selector

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           env_parameters: EnvironmentParametersSplitting) -> "AgentGridMultiStepLearnerPolicySplitting":
        informer = InformerSplitting.create(env_parameters)
        return AgentGridMultiStepLearnerPolicySplitting(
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
