"""Bundles everything a Monte Carlo policy evaluator needs.

Exactly one of ``state_memory``/``state_action_memory`` is populated per
evaluator type (``StatePolicyEvaluationMc`` uses ``state_memory`` only,
``StateActionPolicyEvaluationMc`` uses ``state_action_memory`` only); the
other stays ``None``. Mutable, since ``error_list`` and the memory are
both updated in place during ``evaluate()``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import EvaluatorSettings
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


@dataclass
class EvaluatorDependencies:
    start_state_supplier: Any
    episode_generator: Any
    state_memory: Any
    state_action_memory: Any
    learning_rate: LogarithmicDecay
    settings: EvaluatorSettings
    error_list: list[float]
