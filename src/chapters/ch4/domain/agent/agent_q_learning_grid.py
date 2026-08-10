"""Q-Learning agent for grid environments (off-policy one-step TD control).

Java reference: chapters.ch4.domain.agent.AgentQLearningGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\agent\\AgentQLearningGrid.java)

    chooseAction(state, probRandom) -> actionSelector.chooseActionEpsilonGreedy(...)
    calculateValueTarget(e):
        qNextMax = memory.getValueOfBestAction(e.stateNext())
        return ValueCalculator.calculateTargetValue(
            e.isTransitionToTerminal(), e.reward(), qNextMax, agentParameters.discountFactor())

The defining Q-Learning trait (ch4-analysis.md section 6): OFF-POLICY --
bootstraps off the MAX over next-state action values, independent of
whichever action might actually be chosen next (even if the experience
happens to carry an ``action_next``, e.g. because it was built by a
Sarsa-shaped trainer -- see ``test_trainers_road.py``'s documented Java
test quirk).

``memory``/``action_selector`` are exposed as plain public attributes
(mirroring Java's ``@Getter`` on the corresponding fields), used directly
by ``tests/chapters/ch4/test_agent_q_learning_grid.py`` to pre-seed
next-state values without a ``fit_memory`` round-trip.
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


class AgentQLearningGrid:
    def __init__(self, agent_parameters: AgentGridParameters, memory: StateActionMemoryGrid,
                 action_selector: ActionSelectorGrid) -> None:
        self.agent_parameters = agent_parameters
        self.memory = memory
        self.action_selector = action_selector

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           informer_params: InformerGridParamsI) -> "AgentQLearningGrid":
        return AgentQLearningGrid(
            agent_parameters,
            StateActionMemoryGrid.of(agent_parameters, informer_params),
            ActionSelectorGrid.of(informer_params),
        )

    def choose_action(self, state: StateGrid, prob_random: float) -> ActionGrid:
        return self.action_selector.choose_action_epsilon_greedy(state, prob_random, self.memory)

    def choose_action_no_exploration(self, state: StateGrid) -> ActionGrid:
        return self.choose_action(state, _ZERO_PROBABILITY)

    def fit_memory(self, experience: ExperienceGrid, learning_rate: float) -> None:
        self.memory.fit(experience.state, experience.action,
                         self.calculate_value_target(experience), learning_rate)

    def calculate_value_target(self, e: ExperienceGrid) -> float:
        q_next_max = self.memory.get_value_of_best_action(e.state_next())
        return calculate_target_value(
            e.is_transition_to_terminal(), e.reward(), q_next_max, self.agent_parameters.discount_factor)

    def read_value(self, state: StateGrid) -> float:
        return self.memory.get_value_of_best_action(state)

    def read(self, state: StateGrid, action: ActionGrid) -> float:
        return self.memory.read(state, action)

    def get_number_of_items_in_memory(self) -> int:
        return self.memory.get_number_of_fitted_state_actions()

    def __repr__(self) -> str:
        return repr(self.memory)
