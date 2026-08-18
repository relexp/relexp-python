"""A single decision point in the MCTS search tree. Folds Java's
``Node``/``NodeInfo``/``Family`` three-way split into one class (no
behavior worth preserving as a separate wrapper) -- every accessor
previously reached through ``node.info().xxx()`` in Java is a plain method
here.

``state()`` reads ``experience.state_new`` -- a node's state is always the
POST-transition state (the state you'd be in after taking the node's
action from its parent), never the pre-transition state. Equality/hash
mirror Java's ``Node`` (``name`` + ``experience``, hash from ``experience``
alone), which matters since nodes are used as dict keys during UCT
selection.
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.statistics import Statistics

S = TypeVar("S")
A = TypeVar("A")


class Node(Generic[S, A]):
    def __init__(self, name: str, parent: "Node[S, A] | None", experience: Experience[S, A],
                 actions_available: list[A]):
        self.name = name
        self.parent = parent
        self.experience = experience
        self.actions_available = actions_available
        self.children: list["Node[S, A]"] = []
        self.statistics = Statistics.initial()

    @staticmethod
    def of(name: str, parent: "Node[S, A] | None", experience: Experience[S, A],
           actions_available: list[A]) -> "Node[S, A]":
        return Node(name, parent, experience, actions_available)

    def state(self) -> S:
        return self.experience.state_new

    def action(self) -> A:
        return self.experience.action

    def reward(self) -> float:
        return self.experience.reward

    def is_terminal(self) -> bool:
        return self.experience.is_terminal

    def is_fail(self) -> bool:
        return self.experience.is_fail

    def is_root(self) -> bool:
        return self.parent is None

    def value(self) -> float:
        return self.statistics.value

    def count(self) -> int:
        return self.statistics.count

    def is_all_actions_tried(self) -> bool:
        return len(self.children) == len(self.actions_available)

    def is_leaf(self) -> bool:
        return not self.is_all_actions_tried()

    def is_expandable(self) -> bool:
        return not self.is_terminal()

    def is_simulate(self) -> bool:
        return not self.is_terminal()

    def tried_actions(self) -> list[A]:
        return [child.action() for child in self.children]

    def non_tried_actions(self) -> list[A]:
        tried = self.tried_actions()
        return [action for action in self.actions_available if action not in tried]

    def is_child_present(self, action: A) -> bool:
        return any(child.action() == action for child in self.children)

    def value_child(self, action: A) -> float:
        matches = [child.value() for child in self.children if child.action() == action]
        if not matches:
            raise ValueError(f"Child not found, a={action}")
        return sum(matches)

    def child_for_action(self, action: A) -> "Node[S, A] | None":
        for child in self.children:
            if child.action() == action:
                return child
        return None

    def add_child(self, child: "Node[S, A]") -> None:
        self.children.append(child)

    def update(self, learning_rate: float, single_return: float) -> None:
        self.statistics.update(learning_rate, single_return)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Node):
            return NotImplemented
        return self.name == other.name and self.experience == other.experience

    def __hash__(self) -> int:
        return hash(self.experience)

    def __repr__(self) -> str:
        return (f"{self.name}, Action{{{self.action()}}}, State{{{self.state()}}}, "
                f"Reward{{{self.reward()}}}, isTerm{{{self.is_terminal()}}}, "
                f"isFail{{{self.is_fail()}}}, Statistics{{count={self.count()}, value={self.value()}}}")
