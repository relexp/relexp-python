"""Double-DQN-style target computation: the best action for the next state
is SELECTED by the LIVE network (``choose_action_no_exploration``), but its
value is EVALUATED by the TARGET network (``read_target_memory``) -- not
the target network's own argmax. ``target = reward`` for terminal
transitions (bootstrap term dropped entirely), else ``reward +
discount_factor * value_best_action``. Always bootstraps off
``e.state_new()``, never ``e.state``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import ActionAndItsValue, find_action_value
from src.chapters.ch12.domain.inv_pendulum.trainer.experience_pendulum import ExperiencePendulum


@dataclass
class TargetCalculator:
    dependencies: object

    @staticmethod
    def of(dependencies) -> "TargetCalculator":
        return TargetCalculator(dependencies)

    def calculate_targets(self, mini_batch: list[ExperiencePendulum]) -> list[ActionAndItsValue]:
        discount_factor = self.dependencies.trainer_parameters.discount_factor
        av_list = []
        for e in mini_batch:
            s_new = e.state_new()
            a_best = self.dependencies.agent.choose_action_no_exploration(s_new)
            value_best_action = find_action_value(a_best, self.dependencies.agent.read_target_memory(s_new)).action_value
            target_value = e.reward() if e.is_terminal() else e.reward() + discount_factor * value_best_action
            av_list.append(ActionAndItsValue.of(e.action, target_value))
        return av_list
