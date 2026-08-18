"""Jumper tree fixtures: a bare synthetic root (``only_root``), and a
hand-built 2-level tree (``tiny_tree``, root + one "UP" child + one "N"
child, both stepped once from the root's start state) used by
``RunnerDotFileGenerator`` and several tests as a fixed small fixture.
"""
from __future__ import annotations

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.domain.tree.tree import Tree
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper


def only_root() -> Node:
    return Node.of(
        "root",
        None,
        Experience.no_term(None, None, 0.0, StateJumper.zero_height()),
        ActionJumper.actions(),
    )


def tiny_tree() -> Tree:
    root = only_root()
    environment = EnvironmentJumper.of(produce())
    state = root.state()
    action_up = ActionJumper.UP
    action_down = ActionJumper.N
    exp_up = Experience.of(state, action_up, environment.step(state, action_up))
    exp_down = Experience.of(state, action_down, environment.step(state, action_down))
    node_child_up = Node.of("1_0", root, exp_up, ActionJumper.actions())
    node_child_down = Node.of("1_1", root, exp_down, ActionJumper.actions())
    root.add_child(node_child_up)
    root.add_child(node_child_down)
    return Tree.of(root)
