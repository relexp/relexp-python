"""Samples the walk's start state uniformly from the half-open range
``[min(NON_TERMINAL_POSITIONS), max(NON_TERMINAL_POSITIONS))``.

This matches Java's ``RandUtil.getRandomIntNumber(min, max)`` exclusive-
upper-bound semantics exactly: since ``NON_TERMINAL_POSITIONS=[2,3,4]``,
only {2,3} are ever drawn as a start state -- x=4 is listed as
non-terminal (and does get reached and updated via in-episode
transitions) but is never itself a start state. A real Java quirk,
preserved deliberately.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch5.implem.walk.environment_walk import NAME as ENVIRONMENT_NAME
from src.chapters.ch5.implem.walk.random_walk_parameters import NON_TERMINAL_POSITIONS
from src.chapters.ch5.implem.walk.state_walk import StateWalk


@dataclass
class StartStateSupplierWalk:
    @staticmethod
    def create() -> "StartStateSupplierWalk":
        return StartStateSupplierWalk()

    def environment_name(self) -> str:
        return ENVIRONMENT_NAME

    def get_start_state(self) -> StateWalk:
        return StateWalk.of(random.randrange(min(NON_TERMINAL_POSITIONS), max(NON_TERMINAL_POSITIONS)))
