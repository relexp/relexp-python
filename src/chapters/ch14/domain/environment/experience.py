"""A single transition recorded for the replay buffer: the state an action
was taken from, the action, the reward and outcome, and the resulting new
state (``state`` and ``state_new`` follow the same before/after convention
used throughout this chapter -- do not swap them).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from src.chapters.ch14.domain.environment.step_return import StepReturn

S = TypeVar("S")
A = TypeVar("A")


@dataclass(frozen=True)
class Experience(Generic[S, A]):
    state: S
    action: A
    reward: float
    state_new: S
    is_terminal: bool
    is_fail: bool

    @staticmethod
    def of(state: S, action: A, step_return: StepReturn) -> "Experience":
        return Experience(
            state=state,
            action=action,
            reward=step_return.reward,
            state_new=step_return.state_new,
            is_terminal=step_return.is_terminal,
            is_fail=step_return.is_fail,
        )
