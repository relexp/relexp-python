"""Fixed (non-learned) policies for the chapter-3 splitting-path grid.

Java reference: chapters.ch3.policies.SplittingPathPolicyI,
SplittingPathPolicyOptimal, SplittingPathPolicyRandom
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\policies\\SplittingPathPolicyI.java,
 .../SplittingPathPolicyOptimal.java, .../SplittingPathPolicyRandom.java)

``SplittingPathPolicyI`` is a one-method interface
(``chooseAction(StateGrid) -> ActionGrid``) -- translated as a
``typing.Protocol`` (no default logic to share).

* ``SplittingPathPolicyOptimal`` -- East everywhere except North at the
  split state (leads to the (5,2) reward-1 goal).
* ``SplittingPathPolicyRandom`` -- East everywhere except at the split
  state, where it picks North or South with 50/50 probability (a coin
  flip against a uniform draw in [0, 1), via stdlib ``random.random()``
  -- unseeded, matching Java's unseeded ``Math.random()``-based
  ``RandUtil.randomNumberBetweenZeroAndOne()``).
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
