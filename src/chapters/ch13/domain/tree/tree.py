"""The search tree built up by MCTS -- folds Java's ``Tree``+``TreeInfo``
into one class. ``number_of_nodes()``/``depth()``/``min_value()``/
``max_value()`` mirror Java's recursion exactly, quirks included (e.g.
``number_of_nodes()``'s recursion undercounts a leaf-root by design --
verified against ``tinyTree()`` == 3 nodes, do not "clean up" without
re-checking that ground truth).
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.tree.node import Node

S = TypeVar("S")
A = TypeVar("A")


class Tree(Generic[S, A]):
    def __init__(self, root: Node[S, A]):
        self.root = root

    @staticmethod
    def of(root: Node[S, A]) -> "Tree[S, A]":
        return Tree(root)

    def depth(self) -> int:
        return self._recursive_depth(self.root, 0, 1)

    def number_of_nodes(self) -> int:
        return self._recursive_count_nodes(self.root, 1)

    def number_of_nodes_max_any_depth(self) -> int:
        n_max = 0
        for i in range(self.depth()):
            n_max = max(n_max, len(self.nodes_at_depth(i)))
        return n_max

    def nodes_at_depth(self, depth: int) -> list[Node[S, A]]:
        return self._recursive_nodes_at_depth(self.root, depth, 0, [])

    def min_value(self) -> float:
        return self._recursive_extreme(self.root, float("inf"), True)

    def max_value(self) -> float:
        return self._recursive_extreme(self.root, float("-inf"), False)

    def to_string(self) -> str:
        lines: list[str] = []
        self._recursive_print(self.root, 0, lines)
        return "\n".join(lines)

    def _recursive_print(self, node: Node[S, A], depth: int, lines: list[str]) -> None:
        lines.append(" " * depth + repr(node))
        for child in node.children:
            self._recursive_print(child, depth + 1, lines)

    def _recursive_nodes_at_depth(self, parent: Node[S, A], depth: int, current_depth: int,
                                   nodes: list[Node[S, A]]) -> list[Node[S, A]]:
        if current_depth == depth:
            nodes.append(parent)
            return nodes
        for child in parent.children:
            nodes = self._recursive_nodes_at_depth(child, depth, current_depth + 1, nodes)
        return nodes

    def _recursive_depth(self, node: Node[S, A], max_depth: int, depth: int) -> int:
        if len(node.children) == 0:
            return depth
        for child in node.children:
            max_depth = max(max_depth, self._recursive_depth(child, max_depth, depth + 1))
        return max_depth

    def _recursive_count_nodes(self, node: Node[S, A], count: int) -> int:
        if len(node.children) == 0:
            return count
        for child in node.children:
            count = self._recursive_count_nodes(child, count) + 1
        return count

    def _recursive_extreme(self, node: Node[S, A], value: float, is_min: bool) -> float:
        if len(node.children) == 0:
            return self._get_extreme(node, value, is_min)
        for child in node.children:
            value = self._recursive_extreme(child, self._get_extreme(node, value, is_min), is_min)
        return value

    @staticmethod
    def _get_extreme(node: Node[S, A], value: float, is_min: bool) -> float:
        return min(value, node.value()) if is_min else max(value, node.value())
