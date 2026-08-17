"""Builds a fully-wired ``TrainerDependencies``.

KNOWN JAVA BUG, reproduced literally (see claude/translation/ch12-analysis.md
## 10). ``create_for_trainer_running`` never applies ``max_time=20`` to its
pendulum parameters -- in Java, ``pendulumParameters.withMaxTime(20)`` is
called but its (immutable-record) result is discarded, so the environment
actually trains with ``max_time=10`` (inherited from
``create_for_trainer_test``). ``create_for_animation`` does NOT have this
bug -- it correctly applies ``max_time=20``.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch12.domain.inv_pendulum.agent.agent_pendulum import AgentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.environment_pendulum import EnvironmentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import StartStateSupplierEnum
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_dependencies_pendulum import TrainerDependencies
from src.chapters.ch12.factory import agent_parameters_factory, pendulum_parameters_factory, trainer_parameters_factory
from src.chapters.ch12.factory.hyper_parameters_pendulum import HyperParametersPendulum


def create_for_test() -> TrainerDependencies:
    agent_parameters = agent_parameters_factory.create_for_test()
    trainer_parameters = trainer_parameters_factory.create_for_test()
    agent = AgentPendulum.of(agent_parameters, trainer_parameters)
    pendulum_parameters = pendulum_parameters_factory.create_for_test()
    environment = EnvironmentPendulum.of(pendulum_parameters)
    start_state_supplier = StartStateSupplierEnum.RANDOM_SMALL_ANGLE_ZERO_SPEED.create()
    return TrainerDependencies.of(agent, environment, trainer_parameters, start_state_supplier)


def create_for_trainer_test() -> TrainerDependencies:
    agent_parameters = agent_parameters_factory.create_for_trainer_test()
    trainer_parameters = trainer_parameters_factory.create_for_trainer_test()
    agent = AgentPendulum.of(agent_parameters, trainer_parameters)
    pendulum_parameters = pendulum_parameters_factory.create_for_trainer_test()
    environment = EnvironmentPendulum.of(pendulum_parameters)
    start_state_supplier = StartStateSupplierEnum.RANDOM_SMALL_ANGLE_ZERO_SPEED.create()
    return TrainerDependencies.of(agent, environment, trainer_parameters, start_state_supplier)


def create_for_trainer_running(hp: HyperParametersPendulum) -> TrainerDependencies:
    agent_parameters = agent_parameters_factory.create_for_trainer_running(hp.n_hidden_layers, hp.n_hidden_units)
    trainer_parameters = trainer_parameters_factory.create_for_trainer_running(
        hp.n_episodes, hp.learning_rate_start_end, hp.size_mini_batch)
    agent = AgentPendulum.of(agent_parameters, trainer_parameters)
    pendulum_parameters = (
        pendulum_parameters_factory.create_for_trainer_running_fail_penalty() if hp.is_fail_penalty
        else pendulum_parameters_factory.create_for_trainer_running_closer_to_ref_reward())
    # KNOWN JAVA BUG, reproduced literally (see module docstring): the
    # intended `.withMaxTime(20)` is never applied here -- max_time stays
    # at 10 (inherited from create_for_trainer_test).
    environment = EnvironmentPendulum.of(pendulum_parameters)
    ss_sup = (
        StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pendulum_parameters) if hp.is_random_start
        else StartStateSupplierEnum.SMALL_ANGLE_ZERO_SPEED.create())
    return TrainerDependencies.of(agent, environment, trainer_parameters, ss_sup)


def create_for_animation(hp: HyperParametersPendulum) -> TrainerDependencies:
    agent_parameters = agent_parameters_factory.create_for_trainer_running(hp.n_hidden_layers, hp.n_hidden_units)
    trainer_parameters = trainer_parameters_factory.create_for_trainer_running(
        hp.n_episodes, hp.learning_rate_start_end, hp.size_mini_batch)
    agent = AgentPendulum.of(agent_parameters, trainer_parameters)
    pendulum_parameters = (
        pendulum_parameters_factory.create_for_trainer_running_fail_penalty() if hp.is_fail_penalty
        else pendulum_parameters_factory.create_for_trainer_running_closer_to_ref_reward())
    # Correctly applied here (unlike create_for_trainer_running above).
    environment = EnvironmentPendulum.of(dataclasses.replace(pendulum_parameters, max_time=20.0))
    ss_sup = (
        StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pendulum_parameters) if hp.is_random_start
        else StartStateSupplierEnum.SMALL_ANGLE_ZERO_SPEED.create())
    return TrainerDependencies.of(agent, environment, trainer_parameters, ss_sup)
