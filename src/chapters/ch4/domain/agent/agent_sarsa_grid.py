"""Sarsa agent for grid environments (on-policy one-step TD control).

Java reference: chapters.ch4.domain.agent.AgentSarsaGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\agent\\AgentSarsaGrid.java)

    calculateValueTarget(e):
        Preconditions.checkArgument(e.actionNext().isPresent(), "Action next is not present")
        qNext = memory.read(e.stateNext(), e.actionNext().orElseThrow())
        return ValueCalculator.calculateTargetValue(
            e.isTransitionToTerminal(), e.reward(), qNext, agentParameters.discountFactor())

The defining Sarsa trait (ch4-analysis.md section 6): ON-POLICY --
bootstraps off ``Q(s', a_next)`` where ``a_next`` is the action ACTUALLY
chosen for the next step (carried on the experience, built via
``ExperienceGrid.of_sarsa``), not the max over next-state actions.

The "action_next must be present" precondition fires UNCONDITIONALLY,
before the terminal/non-terminal branch -- i.e. even a TERMINAL
experience (whose target would have discarded ``q_next`` anyway) still
requires ``action_next``, or it raises ``ValueError`` (translating Java's
``Preconditions.checkArgument``). Building a Sarsa experience via
``ExperienceGrid.of_sars`` (missing ``action_next``) instead of
``of_sarsa`` is a translation bug, not a valid variant.
"""
from __future__ import annotations

from src.core.gadget.training.value_calculator import calculate_target_value
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.action_selector_grid import ActionSelectorGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid

_ZERO_PROBABILITY = 0.0


class AgentSarsaGrid:
    def __init__(self, agent_parameters: AgentGridParameters, memory: StateActionMemoryGrid,
                 action_selector: ActionSelectorGrid) -> None:
        self.agent_parameters = agent_parameters
        self.memory = memory
        self.action_selector = action_selector

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           informer: InformerGridParamsI) -> "AgentSarsaGrid":
        return AgentSarsaGrid(
            agent_parameters,
            StateActionMemoryGrid.of(agent_parameters, informer),
            ActionSelectorGrid.of(informer),
        )

    def choose_action(self, state: StateGrid, prob_random: float) -> ActionGrid:
        return self.action_selector.choose_action_epsilon_greedy(state, prob_random, self.memory)

    def choose_action_no_exploration(self, state: StateGrid) -> ActionGrid:
        return self.choose_action(state, _ZERO_PROBABILITY)

    def fit_memory(self, e: ExperienceGrid, learning_rate: float) -> None:
        self.memory.fit(e.state, e.action, self.calculate_value_target(e), learning_rate)

    def calculate_value_target(self, experience: ExperienceGrid) -> float:
        if not experience.is_action_next_present():
            raise ValueError("Action next is not present")
        q_next = self.memory.read(experience.state_next(), experience.action_next)
        return calculate_target_value(
            experience.is_transition_to_terminal(), experience.reward(), q_next,
            self.agent_parameters.discount_factor)

    def read_value(self, state: StateGrid) -> float:
        return self.memory.get_value_of_best_action(state)

    def read(self, state: StateGrid, action: ActionGrid) -> float:
        return self.memory.read(state, action)

    def get_number_of_items_in_memory(self) -> int:
        return self.memory.get_number_of_fitted_state_actions()

    def __repr__(self) -> str:
        return repr(self.memory)
