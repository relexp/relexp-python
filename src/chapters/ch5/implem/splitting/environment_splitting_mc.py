"""Chapter 5's splitting-path Monte Carlo environment: a pure adapter
over chapter 3's ``EnvironmentSplittingPath``, introducing no new grid
mechanics.

DOCUMENTED JAVA BUG, preserved not fixed: the instance method ``name()``
returns the lowercase literal "splitting", while the class constant
``NAME`` (the one every start-state supplier's ``environment_name()``
actually returns) is "Splitting". Nothing in chapter 5 cross-checks
these two strings against each other, so the mismatch is currently
inert -- report, don't silently unify.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from src.chapters.ch3.implem.environment_parameters_splitting import EnvironmentParametersSplitting
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch5.domain.environment.environment_mc import StepReturnMc
from src.chapters.ch5.implem.splitting.action_splitting_mc import ActionSplittingMc
from src.chapters.ch5.implem.splitting.splitting_path_adapter import SplittingPathAdapter
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


@dataclass
class EnvironmentSplittingMc:
    NAME: ClassVar[str] = "Splitting"

    splitting_path_adapter: SplittingPathAdapter

    @staticmethod
    def of(parameters: EnvironmentParametersSplitting) -> "EnvironmentSplittingMc":
        environment = EnvironmentSplittingPath.of(parameters)
        return EnvironmentSplittingMc(SplittingPathAdapter.of(environment))

    def name(self) -> str:
        return "splitting"

    def step(self, state: StateSplittingMc, action: ActionSplittingMc) -> StepReturnMc:
        return self.splitting_path_adapter.step(state, action)
