"""The DQN agent: a live/target ``AgentMemory`` pair plus the
``PendulumScaler`` used to normalize states before they reach the network.

Q-value scaling: only network INPUTS (angle, angular speed) are normalized
via the scaler; network OUTPUTS (Q-values) are used completely raw and
unscaled everywhere, matching Java's commented-out output
denormalization/normalization calls in ``getActionAndItsValues``/
``createOutData`` -- do not "complete" that scaling here.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import ActionAndItsValue
from src.chapters.ch12.domain.inv_pendulum.agent.agent_memory_pendulum import AgentMemory
from src.chapters.ch12.domain.inv_pendulum.agent.agent_parameters_pendulum import AgentParameters
from src.chapters.ch12.domain.inv_pendulum.agent.pendulum_scaler import PendulumScaler
from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_parameters_pendulum import TrainerParameters


@dataclass
class AgentPendulum:
    agent_parameters: AgentParameters
    trainer_parameters: TrainerParameters
    memory: AgentMemory
    memory_tar: AgentMemory
    scaler: PendulumScaler

    @staticmethod
    def of(agent_parameters: AgentParameters, trainer_parameters: TrainerParameters) -> "AgentPendulum":
        memory = AgentMemory.of(agent_parameters, trainer_parameters)
        memory_tar = AgentMemory.of(agent_parameters, trainer_parameters)
        memory_tar.copy(memory)
        return AgentPendulum(agent_parameters, trainer_parameters, memory, memory_tar,
                              PendulumScaler.of(agent_parameters))

    def choose_action(self, state: StatePendulum, prob_random: float) -> ActionPendulum:
        return ActionPendulum.random() if random.random() < prob_random else self.choose_action_no_exploration(state)

    def choose_action_no_exploration(self, state: StatePendulum) -> ActionPendulum:
        return max(self.read(state), key=lambda av: av.action_value).action

    def fit(self, states: list[StatePendulum], actions_and_targets: list[ActionAndItsValue], lr: float) -> None:
        if len(states) != len(actions_and_targets):
            raise ValueError("states and actions must have the same size")
        if len(states) == 0:
            raise ValueError("not enough data to fit")
        inputs = [self._state_as_normalised_list(s) for s in states]
        out_data = self._create_out_data(inputs, actions_and_targets)
        rows = list(zip(inputs, out_data))
        random.shuffle(rows)
        shuffled_inputs = [row[0] for row in rows]
        shuffled_out_data = [row[1] for row in rows]
        self.memory.fit(shuffled_inputs, shuffled_out_data, lr)

    def copy_params_to_target_net(self) -> None:
        self.memory_tar.copy(self.memory)

    def copy_params_from_target_net(self) -> None:
        self.memory.copy(self.memory_tar)

    def read(self, state: StatePendulum) -> list[ActionAndItsValue]:
        return self._get_action_and_its_values(state, self.memory)

    def read_target_memory(self, state: StatePendulum) -> list[ActionAndItsValue]:
        return self._get_action_and_its_values(state, self.memory_tar)

    def read_value(self, state: StatePendulum) -> float:
        av_list = self._get_action_and_its_values(state, self.memory)
        return max((av.action_value for av in av_list), default=0.0)

    def loss(self) -> float:
        return self.memory.loss()

    def _get_action_and_its_values(self, state: StatePendulum, memory: AgentMemory) -> list[ActionAndItsValue]:
        output = memory.predict([self._state_as_normalised_list(state)])[0]
        actions = ActionPendulum.get_all_actions()
        return [ActionAndItsValue.of(actions[i], output[i]) for i in range(len(actions))]

    def _create_out_data(
            self, inputs: list[list[float]], av_list: list[ActionAndItsValue],
    ) -> list[list[float]]:
        # Key feature: only update the Q-value for the action taken -- start
        # from the (frozen) target memory's own predictions on these inputs,
        # then overwrite only the acted-on action's column.
        target_predictions = [list(row) for row in self.memory_tar.predict(inputs)]
        actions = ActionPendulum.get_all_actions()
        for i, av in enumerate(av_list):
            target_predictions[i][actions.index(av.action)] = av.action_value
        return target_predictions

    def _state_as_normalised_list(self, s: StatePendulum) -> list[float]:
        return [self.scaler.normalise_angle(s.angle), self.scaler.normalise_angular_speed(s.angular_speed)]
