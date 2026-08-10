"""Deterministic dice start-state supplier: every episode begins at
(sum=0, count=0).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.implem.dice.environment_dice import NAME as ENVIRONMENT_NAME
from src.chapters.ch5.implem.dice.state_dice import StateDice


@dataclass
class StartStateSupplierDice:
    @staticmethod
    def create() -> "StartStateSupplierDice":
        return StartStateSupplierDice()

    def environment_name(self) -> str:
        return ENVIRONMENT_NAME

    def get_start_state(self) -> StateDice:
        return StateDice.start()
