"""Assembles the full ``OuterDependencies`` bundle for the jumper scenario:
its (small) test search settings or a runner-overridden variant, its
environment, node-naming function, and rollout policy.
"""
from __future__ import annotations

from src.chapters.ch13.domain.searcher.outer_dependencies import OuterDependencies
from src.chapters.ch13.factory.jumper import factory_searcher_parameters_jumper
from src.chapters.ch13.factory.jumper.factory_name_function_jumper import rand_3_digit_climber
from src.chapters.ch13.factory.jumper.factory_rollout_policy_jumper import rollout_policy
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.factory.jumper.runner_settings import RunnerSettings
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper


def test() -> OuterDependencies:
    return OuterDependencies(
        searcher_settings=factory_searcher_parameters_jumper.test(),
        environment=EnvironmentJumper.of(produce()),
        name_function=rand_3_digit_climber,
        rollout_policy=rollout_policy,
    )


def runner(max_iterations: int, runner_settings: RunnerSettings) -> OuterDependencies:
    return OuterDependencies(
        searcher_settings=factory_searcher_parameters_jumper.runner(max_iterations, runner_settings),
        environment=EnvironmentJumper.of(produce()),
        name_function=rand_3_digit_climber,
        rollout_policy=rollout_policy,
    )
