"""Assembles the full ``EvaluatorDependencies`` for chapter 5's
random-walk state-value MC evaluation: flat learning rate 0.001,
gamma=1, 10,000 episodes by default.

``n_iterations`` is exposed as an override (Java hardcodes it via a
static ``SETTINGS`` constant) so runners/tests can exercise a smaller
workload without touching production defaults.
"""
from __future__ import annotations

from src.chapters.ch5.domain.episode_generator.episode_generator import EpisodeGenerator
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.chapters.ch5.factory.grid_parameters_walk_factory import produce as produce_parameters
from src.chapters.ch5.implem.walk.environment_walk import EnvironmentWalk
from src.chapters.ch5.implem.walk.memory_walk import MemoryWalk
from src.chapters.ch5.implem.walk.policy_mc_walk import PolicyMcWalk
from src.chapters.ch5.implem.walk.start_state_supplier_walk import StartStateSupplierWalk

LEARNING_RATE = 0.001
GAMMA = 1.0
N_ITERATIONS = 10_000


def produce(n_iterations: int = N_ITERATIONS) -> EvaluatorDependencies:
    parameters = produce_parameters()
    policy = PolicyMcWalk.create()
    environment = EnvironmentWalk.of(parameters)
    settings = EvaluatorSettings.of((LEARNING_RATE, LEARNING_RATE), GAMMA, n_iterations)
    return EvaluatorDependencies(
        start_state_supplier=StartStateSupplierWalk.create(),
        episode_generator=EpisodeGenerator.of(environment, policy),
        state_memory=MemoryWalk.create(),
        state_action_memory=None,
        learning_rate=settings.get_decaying_learning_rate(),
        settings=settings,
        error_list=[],
    )
