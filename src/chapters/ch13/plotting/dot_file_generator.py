"""Graphviz ``.dot`` text export of an MCTS search tree -- a diagnostic
visualization of the tree's shape and value landscape (one node per
``Node``, labeled with its name/action and a ``<count|value>`` pair;
edges belonging to a supplied "best path" are drawn thick, all others
thin), not a data-series chart. A depth cutoff keeps very large trees
(e.g. lane_change's tens-of-thousands-of-node search) exportable as a
manageable graph file. No PNG rendering happens here -- that is an
external ``dot`` CLI invocation, same as the Java reference.
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.domain.tree.tree import Tree

S = TypeVar("S")
A = TypeVar("A")

PENWIDTH_THICK = "3"
PENWIDTH_THIN = "1"


class DotFileGenerator(Generic[S, A]):
    def __init__(self, max_depth: float):
        self.max_depth = max_depth

    @staticmethod
    def init(max_depth: int | None = None) -> "DotFileGenerator[S, A]":
        return DotFileGenerator(float("inf") if max_depth is None else max_depth)

    def generate_dot(self, tree: Tree[S, A], best_path: list[Node[S, A]] | None = None) -> str:
        lines = ["digraph MCTS {", "node [shape=ellipse];"]
        visited: list[Node[S, A]] = []
        self._traverse(tree.root, best_path, 0, lines, visited)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def write_to_file(self, file_path: str, dot_text: str) -> None:
        with open(file_path, "w") as f:
            f.write(dot_text)

    def _traverse(self, node: Node[S, A], best_path: list[Node[S, A]] | None, depth: int,
                  lines: list[str], visited: list[Node[S, A]]) -> None:
        if node in visited:
            return
        if depth > self.max_depth:
            return
        visited.append(node)
        lines.append(self._text_inside_node(node))
        for child in node.children:
            if depth < self.max_depth:
                lines.append(self._text_for_node_relation(node, child, best_path))
                self._traverse(child, best_path, depth + 1, lines, visited)

    def _text_inside_node(self, node: Node[S, A]) -> str:
        return f'N{node.name} [label="{self._node_label(node)}"];'

    @staticmethod
    def _text_for_node_relation(node: Node[S, A], child: Node[S, A],
                                 best_path: list[Node[S, A]] | None) -> str:
        penwidth = PENWIDTH_THICK if (best_path is not None and child in best_path) else PENWIDTH_THIN
        return f"N{node.name} -> N{child.name}[penwidth={penwidth}];"

    @staticmethod
    def _node_label(node: Node[S, A]) -> str:
        action_name = "" if node.action() is None else str(node.action())
        if node.is_root():
            return f"({node.name})\\n<{node.count()}|{node.value():.1f}>"
        return f"({node.name}|{action_name})\\n<{node.count()}|{node.value():.1f}>"
