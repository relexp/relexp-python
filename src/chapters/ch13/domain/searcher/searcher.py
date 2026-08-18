"""The main Monte Carlo Tree Search loop: for ``max_iterations`` passes,
reset the (reused) path, traverse existing tree nodes via UCT while
fully-expanded and non-terminal and below ``max_tree_depth``, expand one
random untried action if still below ``max_tree_depth``, simulate a
rollout if the reached node is non-terminal, then backpropagate --
UNCONDITIONALLY every iteration, even when expand/simulate were both
skipped because traversal alone already reached a terminal node. The
resulting ``Tree`` (same root object, mutated in place) is returned after
all iterations.

No animation parameter: Java's optional per-iteration animation hooks are
pure side effects with no influence on the search itself, so this is
simply the no-animation ``search(root)`` overload -- also a meaningful
speedup, since re-extracting the optimal path every iteration (as Java's
animated path does) would be prohibitively slow for lane_change's
tens-of-thousands-of-iterations runs.
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.searcher.back_propagator import BackPropagator
from src.chapters.ch13.domain.searcher.expander import Expander
from src.chapters.ch13.domain.searcher.outer_dependencies import OuterDependencies
from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.searcher.selector import Selector
from src.chapters.ch13.domain.searcher.simulator import Simulator
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.domain.tree.tree import Tree

S = TypeVar("S")
A = TypeVar("A")


class Searcher(Generic[S, A]):
    def __init__(self, outer: OuterDependencies[S, A], selector: Selector[S, A],
                 simulator: Simulator[S, A], back_propagator: BackPropagator[S, A],
                 expander: Expander[S, A]):
        self.outer = outer
        self.selector = selector
        self.simulator = simulator
        self.back_propagator = back_propagator
        self.expander = expander

    @staticmethod
    def of(outer: OuterDependencies[S, A]) -> "Searcher[S, A]":
        selector = Selector.of(outer.searcher_settings)
        simulator = Simulator.of(outer.environment, outer.rollout_policy, outer.searcher_settings)
        back_propagator = BackPropagator.of(outer.searcher_settings)
        expander = Expander.of(outer.environment, outer.name_function)
        return Searcher(outer, selector, simulator, back_propagator, expander)

    def search(self, root: Node[S, A]) -> Tree[S, A]:
        path: Path[S, A] = Path.init()
        for _ in range(self.outer.searcher_settings.max_iterations):
            path.reset()
            path.add_node(root)
            current = self._traverse(root, path)
            if current.is_expandable() and self._is_below_max_depth(path):
                current = self._expand(current, path)
            if current.is_simulate():
                self.simulator.simulate(current, path)
            self.back_propagator.update(path)
        return Tree.of(root)

    def _traverse(self, root: Node[S, A], path: Path[S, A]) -> Node[S, A]:
        current = root
        while (not current.is_terminal() and current.is_all_actions_tried()) and self._is_below_max_depth(path):
            current = self.selector.select_from_tried_actions(current)
            path.add_node(current)
        return current

    def _expand(self, current: Node[S, A], path: Path[S, A]) -> Node[S, A]:
        new_child = self.expander.expand(current)
        path.add_node(new_child)
        return new_child

    def _is_below_max_depth(self, path: Path[S, A]) -> bool:
        return path.length_nodes_tree() < self.outer.searcher_settings.max_tree_depth
