"""Bundles everything ``PolicyEvaluatorSplittingPath.evaluate`` needs.

A mutable dataclass, since ``error_list`` and ``memory`` are both updated
in place during evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.start_state_supplier_grid import StartStateSupplierGridI
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid


@dataclass
class EvaluatorDependencies:
    environment: EnvironmentSplittingPath
    memory: StateValueMemoryGrid
    n_fits: int
    learning_rate: LogarithmicDecay
    discount_factor: float
    start_state_supplier: StartStateSupplierGridI
    error_list: list[float]
