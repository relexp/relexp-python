"""Assembles ``EvaluatorDependencies`` for chapter 5's splitting-path MC
evaluation, reusing chapter 3's grid parameters/environment through the
``implem.splitting`` adapter layer.

Both policy variants start at the fixed (0,1) most-left state by
default; ``run.ch5.runner_plot_error_versus_iteration_for_splitting_path``
overrides this with the random supplier for its specific MC-vs-TD
comparison (mirrors Java's ``.withStartStateSupplier(...)`` wither).
"""
from __future__ import annotations

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_ch3_parameters,
)
from src.chapters.ch5.domain.episode_generator.episode_generator import EpisodeGenerator
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.chapters.ch5.implem.splitting.environment_splitting_mc import EnvironmentSplittingMc
from src.chapters.ch5.implem.splitting.policy_mc_splitting_optimal import PolicyMcSplittingOptimal
from src.chapters.ch5.implem.splitting.policy_mc_splitting_random import PolicyMcSplittingRandom
from src.chapters.ch5.implem.splitting.start_state_supplier_most_left_splitting import (
    StartStateSupplierMostLeftSplitting,
)
from src.chapters.ch5.implem.splitting.state_memory_splitting import StateMemorySplitting

LEARNING_RATE = 0.001
GAMMA = 1.0
N_ITERATIONS = 10_000


def produce_optimal_policy(settings: EvaluatorSettings) -> EvaluatorDependencies:
    parameters = produce_ch3_parameters()
    policy = PolicyMcSplittingOptimal.create(parameters)
    return _produce_dependencies(settings, parameters, policy)


def produce_random_policy(settings: EvaluatorSettings) -> EvaluatorDependencies:
    parameters = produce_ch3_parameters()
    policy = PolicyMcSplittingRandom.create(parameters)
    return _produce_dependencies(settings, parameters, policy)


def _produce_dependencies(settings, parameters, policy) -> EvaluatorDependencies:
    environment = EnvironmentSplittingMc.of(parameters)
    return EvaluatorDependencies(
        start_state_supplier=StartStateSupplierMostLeftSplitting.create(),
        episode_generator=EpisodeGenerator.of(environment, policy),
        state_memory=StateMemorySplitting.create(),
        state_action_memory=None,
        learning_rate=settings.get_decaying_learning_rate(),
        settings=settings,
        error_list=[],
    )
