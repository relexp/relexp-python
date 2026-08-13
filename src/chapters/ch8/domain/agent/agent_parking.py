"""On-policy differential (average-reward) semi-gradient Sarsa agent:
epsilon-greedy behavior policy over a tabular ``AgentMemory``, fit via the
TD target ``(reward - reward_average) + gamma * Q(state_new, action_new)``.
The bootstrap action ``action_new`` is the SAME exploratory action the
agent actually takes next (chosen by the same epsilon-greedy policy used
to act) -- this is Sarsa-style on-policy bootstrapping, not Q-learning's
max over next actions.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch8.domain.agent.agent_memory import AgentMemory
from src.chapters.ch8.domain.agent.agent_parking_parameters import AgentParkingParameters
from src.chapters.ch8.domain.agent.experience_parking import ExperienceParking
from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.state_parking import StateParking


@dataclass
class AgentParking:
    agent_parameters: AgentParkingParameters
    memory: AgentMemory

    @staticmethod
    def of(agent_parameters: AgentParkingParameters) -> "AgentParking":
        return AgentParking(agent_parameters, AgentMemory.of(agent_parameters))

    def choose_action(self, s: StateParking, prob_random: float) -> ActionParking:
        return ActionParking.random() if random.random() < prob_random else self.choose_action_no_exploration(s)

    def choose_action_no_exploration(self, s: StateParking) -> ActionParking:
        # Ties (e.g. a never-visited state, where both actions default to
        # the same value) are broken in favor of the first max encountered
        # while iterating action_values -- ACCEPT, per ActionParking.all_actions()'s
        # order. Java's HashMap-based argmax left this genuinely unspecified.
        action_values = self.memory.read_action_values(s)
        return max(action_values, key=action_values.get)

    def fit_memory(self, exp: ExperienceParking, learning_rate: float) -> float:
        value_s_new_a_new = self.memory.read(StateActionParking.of(exp.state_new, exp.action_new))
        q_tar = exp.delta_reward() + self.agent_parameters.gamma * value_s_new_a_new
        sa = StateActionParking.of(exp.state, exp.action)
        return self.memory.fit(sa, q_tar, learning_rate)

    def value(self, s: StateParking) -> float:
        action_best = self.choose_action_no_exploration(s)
        return self.memory.read(StateActionParking.of(s, action_best))
