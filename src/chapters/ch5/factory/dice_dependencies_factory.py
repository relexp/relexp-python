"""Assembles the full ``EvaluatorDependencies`` for chapter 5's dice
state-action MC evaluation.

``prob_random_action=1.0`` makes ``PolicyDice``'s greedy branch
effectively unreachable (``random.random()`` never returns exactly 1.0)
-- the shipped configuration evaluates a fully random T/S policy, not a
genuinely epsilon-greedy one. Preserved as-is, not "fixed", per
ch5-analysis.md. ``n_iterations`` is exposed as an override for the same
reason as ``walk_dependencies_factory.produce``.
"""
from __future__ import annotations

from src.chapters.ch5.domain.episode_generator.episode_generator import EpisodeGenerator
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.chapters.ch5.implem.dice.environment_dice import EnvironmentDice
from src.chapters.ch5.implem.dice.policy_dice import PolicyDice
from src.chapters.ch5.implem.dice.start_state_supplier_dice import StartStateSupplierDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import StateActionMemoryDice

LR_START = 0.1
LR_END = 0.01
GAMMA = 1.0
N_ITERATIONS = 10_000
PROB_RANDOM_ACTION = 1.0


def produce(n_iterations: int = N_ITERATIONS) -> EvaluatorDependencies:
    environment = EnvironmentDice.create()
    settings = EvaluatorSettings.of_random_action_also(
        (LR_START, LR_END), GAMMA, n_iterations, PROB_RANDOM_ACTION
    )
    memory = StateActionMemoryDice.create()
    policy = PolicyDice.of(memory, settings)
    return EvaluatorDependencies(
        start_state_supplier=StartStateSupplierDice.create(),
        episode_generator=EpisodeGenerator.of(environment, policy),
        state_memory=None,
        state_action_memory=memory,
        learning_rate=settings.get_decaying_learning_rate(),
        settings=settings,
        error_list=[],
    )
