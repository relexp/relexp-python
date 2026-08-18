"""UCT (Upper Confidence bound applied to Trees) node selection. Per tried
child: ``+inf`` if unvisited, else ``value + uct_exploration *
sqrt(log(parent_count) / child_count)``; picks the max. Requires
``parent_count > 0`` (``log(0)`` is undefined). Tie-breaking is whatever
order ``max()`` sees first -- not guaranteed identical to Java's own
non-deterministic HashMap-based tie-break, but behaviorally equivalent.
"""
from __future__ import annotations

import math
from typing import Generic, TypeVar

from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters
from src.chapters.ch13.domain.tree.node import Node

S = TypeVar("S")
A = TypeVar("A")


class Selector(Generic[S, A]):
    def __init__(self, search_settings: SearcherParameters):
        self.search_settings = search_settings

    @staticmethod
    def of(search_settings: SearcherParameters) -> "Selector[S, A]":
        return Selector(search_settings)

    def select_from_tried_actions(self, node: Node[S, A]) -> Node[S, A]:
        return self._select_from_tried_actions(node, self.search_settings.uct_exploration)

    def select_greedy_from_tried_actions(self, node: Node[S, A]) -> Node[S, A]:
        return self._select_from_tried_actions(node, 0.0)

    def _select_from_tried_actions(self, node: Node[S, A], uct_exploration: float) -> Node[S, A]:
        tried_actions = node.tried_actions()
        if not tried_actions:
            raise ValueError("No actions available")
        node_value_map = self._create_node_value_map(node, uct_exploration, tried_actions)
        return max(node_value_map, key=node_value_map.get)

    def _value_uct(self, parent: Node[S, A], child: Node[S, A], uct_exploration: float) -> float:
        parent_count = parent.count()
        child_count = child.count()
        child_value = child.value()
        if parent_count <= 0:
            raise ValueError("Parent count cannot be zero")
        if child_count == 0:
            return math.inf
        return child_value + uct_exploration * math.sqrt(math.log(parent_count) / child_count)

    def _create_node_value_map(self, node: Node[S, A], uct_exploration: float,
                                tried_actions: list[A]) -> dict[Node[S, A], float]:
        node_value_map: dict[Node[S, A], float] = {}
        for action in tried_actions:
            child = node.child_for_action(action)
            node_value_map[child] = self._value_uct(node, child, uct_exploration)
        return node_value_map
