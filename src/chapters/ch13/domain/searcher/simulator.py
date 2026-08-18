"""MCTS rollout/simulation: from a starting node, repeatedly applies the
pluggable rollout policy (NOT necessarily uniform-random -- see the
lane_change factory's 80%-favor-ZERO policy) until a terminal state or
``max_depth`` is reached. Simulated nodes are synthetic (named ``"d" +
depth``, not unique across iterations) and never attached to the tree --
they exist only in ``path.simulation``, mutated in place and discarded
after backpropagation. ``depth`` starts at the path's existing tree length
(simulation depth is continuous with tree depth, not restarted at 0).
"""
from __future__ import annotations

from typing import Callable, Generic, TypeVar

from src.chapters.ch13.domain.environment.environment_i import EnvironmentI
from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters
from src.chapters.ch13.domain.tree.node import Node

S = TypeVar("S")
A = TypeVar("A")

NAME_START = "d"


class Simulator(Generic[S, A]):
    def __init__(self, environment: EnvironmentI[S, A], rollout_policy: Callable[[S], A],
                 searcher_settings: SearcherParameters):
        self.environment = environment
        self.rollout_policy = rollout_policy
        self.searcher_settings = searcher_settings

    @staticmethod
    def of(environment: EnvironmentI[S, A], rollout_policy: Callable[[S], A],
           searcher_settings: SearcherParameters) -> "Simulator[S, A]":
        return Simulator(environment, rollout_policy, searcher_settings)

    def simulate(self, node_start: Node[S, A], path: Path[S, A]) -> Path[S, A]:
        node = node_start
        depth = path.length_nodes_tree()
        while self._is_continue_simulation(node, depth):
            exp = self._get_experience(node)
            path.add_experience(exp)
            node = self._get_node_new(depth, node, exp)
            depth += 1
        return path

    def _is_continue_simulation(self, node: Node[S, A], depth: int) -> bool:
        return not node.is_terminal() and depth < self.searcher_settings.max_depth

    @staticmethod
    def _get_node_new(depth: int, node: Node[S, A], exp: Experience[S, A]) -> Node[S, A]:
        return Node.of(f"{NAME_START}{depth}", node, exp, node.actions_available)

    def _get_experience(self, node: Node[S, A]) -> Experience[S, A]:
        state = node.state()
        action = self.rollout_policy(state)
        step_return = self.environment.step(state, action)
        return Experience.of(state, action, step_return)
