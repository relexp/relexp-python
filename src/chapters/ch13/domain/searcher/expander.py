"""MCTS expansion: picks a uniformly random untried action from a node,
steps the environment from that node's state, and attaches the result as
a new child (reusing the SAME fixed ``actions_available`` list the parent
had -- no state-dependent action masking anywhere in this chapter).
"""
from __future__ import annotations

import random
from typing import Callable, Generic, TypeVar

from src.chapters.ch13.domain.environment.environment_i import EnvironmentI
from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node

S = TypeVar("S")
A = TypeVar("A")


class Expander(Generic[S, A]):
    def __init__(self, environment: EnvironmentI[S, A], name_function: Callable[[Experience[S, A]], str]):
        self.environment = environment
        self.name_function = name_function

    @staticmethod
    def of(environment: EnvironmentI[S, A],
           name_function: Callable[[Experience[S, A]], str]) -> "Expander[S, A]":
        return Expander(environment, name_function)

    def expand(self, node: Node[S, A]) -> Node[S, A]:
        action = self._select_from_non_tried_actions(node)
        state = node.state()
        exp = Experience.of(state, action, self.environment.step(state, action))
        node_child = Node.of(self.name_function(exp), node, exp, node.actions_available)
        node.add_child(node_child)
        return node_child

    def _select_from_non_tried_actions(self, node: Node[S, A]) -> A:
        actions = node.non_tried_actions()
        if not actions:
            raise ValueError("No actions available")
        return actions[random.randrange(len(actions))]
