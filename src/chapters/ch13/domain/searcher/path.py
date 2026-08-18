"""The path visited during one MCTS iteration: a tree-traversal phase
(``nodes``, actual ``Node`` objects added to the tree this iteration) and a
simulation/rollout phase (``simulation``, transient ``Experience``s never
materialized as tree nodes). Folds Java's ``Path``+``PathInfo`` into one
class.

``returns(discount)`` -- what ``BackPropagator`` actually uses to update
every tree node -- discounts each reward by ``discount ** i`` using the
ABSOLUTE index within the combined tree+simulation reward list, then takes
a reverse/suffix cumulative sum. ``return_for_pos_in_path(pos, discount)``
is a genuinely different, correctly POSITION-RELATIVE computation (the
"textbook" discounted return from position ``pos``). The two formulas only
coincide when ``discount == 1.0`` -- do not "simplify" ``returns()`` to be
position-relative, they are deliberately different and both are used.
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node
from src.core.learningutils.reward_list_utils import discounted_elements, get_returns

S = TypeVar("S")
A = TypeVar("A")


class Path(Generic[S, A]):
    def __init__(self, nodes: list[Node[S, A]], simulation: list[Experience[S, A]]):
        self.nodes = nodes
        self.simulation = simulation

    @staticmethod
    def init() -> "Path[S, A]":
        return Path([], [])

    @staticmethod
    def of(nodes: list[Node[S, A]], simulation: list[Experience[S, A]]) -> "Path[S, A]":
        return Path(nodes, simulation)

    def add_node(self, node: Node[S, A]) -> None:
        self.nodes.append(node)

    def add_experience(self, exp: Experience[S, A]) -> None:
        self.simulation.append(exp)

    def reset(self) -> None:
        self.nodes.clear()
        self.simulation.clear()

    def length_nodes_tree(self) -> int:
        return len(self.nodes)

    def length_nodes_simulation(self) -> int:
        return len(self.simulation)

    def length(self) -> int:
        return self.length_nodes_tree() + self.length_nodes_simulation()

    def values_tree(self) -> list[float]:
        return [node.value() for node in self.nodes]

    def is_any_fail(self) -> bool:
        return self.is_any_fail_nodes() or self.is_any_fail_experiences()

    def is_any_fail_nodes(self) -> bool:
        return any(node.is_fail() for node in self.nodes)

    def is_any_fail_experiences(self) -> bool:
        return any(exp.is_fail for exp in self.simulation)

    def rewards_tree(self) -> list[float]:
        return [node.reward() for node in self.nodes]

    def rewards_simulation(self) -> list[float]:
        return [exp.reward for exp in self.simulation]

    def rewards_tree_and_simulation(self) -> list[float]:
        return self.rewards_tree() + self.rewards_simulation()

    def returns(self, discount: float) -> list[float]:
        rewards_discounted = discounted_elements(self.rewards_tree_and_simulation(), discount)
        return get_returns(rewards_discounted)

    def is_any_terminal_in_tree(self) -> bool:
        return any(node.is_terminal() for node in self.nodes)

    def is_any_terminal_in_simulation(self) -> bool:
        return any(exp.is_terminal for exp in self.simulation)

    def return_for_pos_in_path(self, pos: int, discount: float) -> float:
        if pos < 0 or pos >= self.length_nodes_tree():
            raise ValueError("pos out of bounds")
        rewards_from_pos = self.rewards_tree_and_simulation()[pos:]
        rewards_discounted = discounted_elements(rewards_from_pos, discount)
        return sum(rewards_discounted)
