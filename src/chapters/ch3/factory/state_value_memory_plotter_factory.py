"""Thin factory for ``StateValueMemoryPlotter``.

Java reference: chapters.ch3.factory.StateValueMemoryPlotterFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\factory\\StateValueMemoryPlotterFactory.java)
"""
from __future__ import annotations

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.plotting.state_value_memory_plotter import StateValueMemoryPlotter
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid


def produce(
    parameters: EnvironmentParametersSplitting, memory: StateValueMemoryGrid
) -> StateValueMemoryPlotter:
    return StateValueMemoryPlotter(memory=memory, parameters=parameters)
