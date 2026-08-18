"""Test-support only: hand-crafted 2-step simulation experience lists from
a given start node, one ending normally (climbs twice without falling)
and one ending in a fail (climbs once, then falls while airborne). Not
used by any production runner -- only by ``TestBackPropagator``'s Python
counterpart.
"""
from __future__ import annotations

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper

UP = ActionJumper.UP
DOWN = ActionJumper.N


def experience_list_jumper_non_fail_end(new_node: Node) -> list[Experience]:
    exp_list: list[Experience] = []
    environment = EnvironmentJumper.of(produce())
    step_return_0 = environment.step(new_node.state(), UP)
    exp_list.append(Experience.of(new_node.state(), UP, step_return_0))
    step_return_1 = environment.step(step_return_0.state_new, UP)
    exp_list.append(Experience.of(step_return_0.state_new, UP, step_return_1))
    return exp_list


def experience_list_jumper_fail_end(new_node: Node) -> list[Experience]:
    exp_list: list[Experience] = []
    environment = EnvironmentJumper.of(produce())
    step_return_0 = environment.step(new_node.state(), UP)
    exp_list.append(Experience.of(new_node.state(), UP, step_return_0))
    step_return_1 = environment.step(step_return_0.state_new, DOWN)
    # Matches Java's FactoryExperienceList exactly: the action recorded here
    # is UP even though DOWN was the action actually stepped -- a Java
    # fixture quirk with no effect on reward/state values, preserved as-is
    # since this is test-support code, not production behavior.
    exp_list.append(Experience.of(step_return_0.state_new, UP, step_return_1))
    return exp_list
