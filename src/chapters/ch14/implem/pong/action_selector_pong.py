"""Generates one random rollout action SEQUENCE of a given depth. Two
heuristics speed up planning: the 2-action "working set" a sequence is
drawn from always excludes having both ``LEFT`` and ``RIGHT`` at once, and
a sequence is runs of the same action with occasional switches rather than
i.i.d. per-step choices (avoids jittery/oscillating rollouts).

DECISION (ch14-conversion-notes.md): Java's "randomly" chosen first action
(``RandUtil.getRandomIntNumber(0, N_ACTIONS - 1)`` with ``N_ACTIONS=2``) is
actually DETERMINISTIC in the shipped Java -- Java's helper truncates
``Math.random() * 1`` toward zero, so it always evaluates to index 0. This
port preserves that exact quirk (always ``selected_items[0]``) rather than
genuinely randomizing, per this project's default "preserve Java's actual
runtime behavior" guidance -- no shipped test distinguishes the two, but a
faithful port should not silently change rollout statistics.
"""
from __future__ import annotations

import random
from typing import List

from src.chapters.ch14.implem.pong.action_pong import ActionPong

N_ACTIONS = 2


class ActionSelectorPong:
    def __init__(self, prob_change: float):
        self.prob_change = prob_change

    @staticmethod
    def of(prob_action_change: float) -> "ActionSelectorPong":
        return ActionSelectorPong(prob_action_change)

    def select_actions(self, depth: int) -> List[ActionPong]:
        possible_actions = self._get_possible_actions()
        return self._get_action_pong_list(depth, possible_actions)

    @staticmethod
    def _get_possible_actions() -> List[ActionPong]:
        """Gets 2 candidate actions that are never both LEFT and RIGHT."""
        actions = list(ActionPong)
        while True:
            random.shuffle(actions)
            selected = actions[:N_ACTIONS]
            is_left_and_right = ActionPong.LEFT in selected and ActionPong.RIGHT in selected
            if not is_left_and_right:
                return selected

    def _get_action_pong_list(self, depth: int, selected_items: List[ActionPong]) -> List[ActionPong]:
        current_action = selected_items[0]
        new_list = [current_action]
        for _ in range(depth - 1):
            if random.random() < self.prob_change:
                current_action = self._get_different_item(current_action, selected_items)
            new_list.append(current_action)
        return new_list

    @staticmethod
    def _get_different_item(item: ActionPong, items: List[ActionPong]) -> ActionPong:
        for candidate in items:
            if candidate != item:
                return candidate
        raise RuntimeError("No different item found")
