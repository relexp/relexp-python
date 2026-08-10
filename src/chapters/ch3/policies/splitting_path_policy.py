"""Fixed (non-learned) policies for the chapter-3 splitting-path grid.

``SplittingPathPolicyOptimal`` goes East everywhere except North at the
split state (toward the reward-1 goal). ``SplittingPathPolicyRandom``
goes East everywhere except at the split state, where it flips an
unseeded 50/50 coin between North and South.
"""
from __future__ import annotations

import random
from typing import Protocol

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


class SplittingPathPolicyI(Protocol):
    def choose_action(self, s: StateGrid) -> ActionGrid:
        ...


class SplittingPathPolicyOptimal:
    def __init__(self, parameters: EnvironmentParametersSplitting) -> None:
        self._informer = InformerSplitting.create(parameters)

    @staticmethod
    def of(parameters: EnvironmentParametersSplitting) -> "SplittingPathPolicyOptimal":
        return SplittingPathPolicyOptimal(parameters)

    def choose_action(self, s: StateGrid) -> ActionGrid:
        return ActionGrid.N if self._informer.is_at_split(s) else ActionGrid.E


class SplittingPathPolicyRandom:
    def __init__(self, parameters: EnvironmentParametersSplitting) -> None:
        self._informer = InformerSplitting.create(parameters)

    @staticmethod
    def of(parameters: EnvironmentParametersSplitting) -> "SplittingPathPolicyRandom":
        return SplittingPathPolicyRandom(parameters)

    def choose_action(self, s: StateGrid) -> ActionGrid:
        north_or_south = ActionGrid.N if random.random() > 0.5 else ActionGrid.S
        return north_or_south if self._informer.is_at_split(s) else ActionGrid.E
