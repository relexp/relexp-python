"""Picks a uniformly random valid splitting-path state, rebuilding
chapter 3's parameters/informer fresh on every call -- mirrors chapter
3's own random-supplier pattern (recompute every call, not cached).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch5.implem.splitting.environment_splitting_mc import EnvironmentSplittingMc
from src.chapters.ch5.implem.splitting.splitting_path_adapter import get_state_grid_mc
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


@dataclass
class StartStateSupplierRandomSplitting:
    @staticmethod
    def create() -> "StartStateSupplierRandomSplitting":
        return StartStateSupplierRandomSplitting()

    def environment_name(self) -> str:
        return EnvironmentSplittingMc.NAME

    def get_start_state(self) -> StateSplittingMc:
        # Local imports avoid a module-load cycle between factory.* and
        # implem.* (mirrors chapter 3's own per-call parameter rebuild).
        from src.chapters.ch3.factory.environment_parameters_splitting_factory import produce
        from src.chapters.ch3.implem.informer_splitting import InformerSplitting

        parameters = produce()
        informer = InformerSplitting.create(parameters)
        state_grid = random.choice(list(informer.get_all_states()))
        return get_state_grid_mc(state_grid)
