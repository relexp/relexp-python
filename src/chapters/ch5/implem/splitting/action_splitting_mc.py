"""Wraps chapter 3's ``ActionGrid`` for chapter 5's Monte Carlo domain.

DELIBERATE DEVIATION FROM JAVA: Java's ``ActionSplittingMc`` has no
``equals``/``hashCode`` override (identity equality only) -- almost
certainly an oversight, since ``StateSplittingMc`` correctly delegates
equality to its wrapped state. This gives ordinary value equality
instead, matching ``StateSplittingMc``'s pattern.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.action_grid import ActionGrid


@dataclass(frozen=True)
class ActionSplittingMc:
    action: ActionGrid

    @staticmethod
    def of(action: ActionGrid) -> "ActionSplittingMc":
        return ActionSplittingMc(action)
