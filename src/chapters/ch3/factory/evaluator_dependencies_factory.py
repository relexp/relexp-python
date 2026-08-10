"""Assembles a full ``EvaluatorDependencies`` for chapter 3's runner.

Uses a learning-rate start equal to its end (0.01), so the schedule is
effectively constant. Discount factor is 1.0 (undiscounted), and start
states are sampled uniformly at random.
"""
from __future__ import annotations

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch3.implem.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch3.implem.start_state_suppliers import (
    StartStateSupplierGridRandomSplitting,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid

LEARNING_RATE_START = 0.01
LEARNING_RATE_END = 0.01
DISCOUNT_FACTOR = 1.0


def produce(n_fits: int) -> EvaluatorDependencies:
    parameters = produce_parameters()
    environment = EnvironmentSplittingPath.of(parameters)
    memory = StateValueMemoryGrid.create_zero_default()
    learning_rate = LogarithmicDecay.of(LEARNING_RATE_START, LEARNING_RATE_END, n_fits)
    return EvaluatorDependencies(
        environment=environment,
        memory=memory,
        n_fits=n_fits,
        learning_rate=learning_rate,
        discount_factor=DISCOUNT_FACTOR,
        start_state_supplier=StartStateSupplierGridRandomSplitting.create(),
        error_list=[],
    )
