"""Fixed most-left start state for ch6's splitting-path trainers."""
from __future__ import annotations

from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.core.gridrl.state_grid import StateGrid


class StartStateGridSupplierMostLeftSplitting:
    @staticmethod
    def create() -> "StartStateGridSupplierMostLeftSplitting":
        return StartStateGridSupplierMostLeftSplitting()

    def environment_name(self) -> str:
        return EnvironmentSplittingPath.NAME

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 1)
