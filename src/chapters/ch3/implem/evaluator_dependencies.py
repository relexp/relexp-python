"""Bundles everything ``PolicyEvaluatorSplittingPath.evaluate`` needs.

Java reference: chapters.ch3.implem.splitting_path_problem.EvaluatorDependencies
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\EvaluatorDependencies.java)

Java is a Lombok ``@Builder record``. ``error_list`` and ``memory`` are
mutated in place during ``evaluate`` (Java: ``d.errorList().clear()`` /
``.add(...)``, ``d.memory().fit(...)``), so this is translated as a plain
(mutable) dataclass rather than a frozen one.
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
