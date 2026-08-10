"""Fixed splitting-path start state (0,1) -- the supplier actually wired
into ``SplittingDependenciesFactory``'s dependencies (though the
MC-vs-TD comparison runner overrides it with the random supplier).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.implem.splitting.environment_splitting_mc import EnvironmentSplittingMc
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


@dataclass
class StartStateSupplierMostLeftSplitting:
    @staticmethod
    def create() -> "StartStateSupplierMostLeftSplitting":
        return StartStateSupplierMostLeftSplitting()

    def environment_name(self) -> str:
        return EnvironmentSplittingMc.NAME

    def get_start_state(self) -> StateSplittingMc:
        return StateSplittingMc.of(0, 1)
