"""A single (state, action, resulting step-return) transition stored in
the replay buffer.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.environment.step_return_pendulum import StepReturnPendulum


@dataclass(frozen=True)
class ExperiencePendulum:
    state: StatePendulum
    action: ActionPendulum
    step_return: StepReturnPendulum

    @staticmethod
    def of(state: StatePendulum, action: ActionPendulum, step_return: StepReturnPendulum) -> "ExperiencePendulum":
        return ExperiencePendulum(state, action, step_return)

    def reward(self) -> float:
        return self.step_return.reward

    def is_terminal(self) -> bool:
        return self.step_return.is_terminal

    def state_new(self) -> StatePendulum:
        return self.step_return.state_new
