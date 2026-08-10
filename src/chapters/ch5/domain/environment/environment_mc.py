"""The step result and one recorded experience shared by all three Monte
Carlo implementations (walk/dice/splitting).

States/actions are duck-typed (each concrete state/action type defines
its own value equality) rather than translated as marker interfaces --
nothing in this domain layer needs a shared base type.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StepReturnMc:
    s_next: Any
    is_fail: bool
    is_terminal: bool
    reward: float

    @staticmethod
    def of(s_next: Any, is_fail: bool, is_terminal: bool, reward: float) -> "StepReturnMc":
        return StepReturnMc(s_next=s_next, is_fail=is_fail, is_terminal=is_terminal, reward=reward)


@dataclass(frozen=True)
class ExperienceMc:
    state: Any
    action: Any
    step_return: StepReturnMc

    @staticmethod
    def of(state: Any, action: Any, step_return: StepReturnMc) -> "ExperienceMc":
        return ExperienceMc(state, action, step_return)
