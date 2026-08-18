"""Extracts the "best known path" from a search tree: starting at the
root, repeatedly picks the greedy (exploration=0) UCT child while the
current node is non-terminal AND fully expanded, stopping the instant a
node with an untried action is reached (even if it already has some tried
children).
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.searcher.selector import Selector
from src.chapters.ch13.domain.tree.node import Node

S = TypeVar("S")
A = TypeVar("A")


class OptimalPathExtractor(Generic[S, A]):
    def __init__(self, dependencies):
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "OptimalPathExtractor[S, A]":
        return OptimalPathExtractor(dependencies)

    def extract(self, root: Node[S, A]) -> Path[S, A]:
        current_node = root
        path: Path[S, A] = Path.init()
        selector = Selector.of(self.dependencies.searcher_settings)
        while not current_node.is_terminal() and not current_node.is_leaf():
            current_node = selector.select_greedy_from_tried_actions(current_node)
            path.add_node(current_node)
        return path
