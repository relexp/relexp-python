"""A single (state, action, reward, resulting state, terminal/fail) MCTS
transition. ``state_new`` is always the post-transition state; a tree
node's own ``state()`` reads this field, never the pre-transition state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from src.chapters.ch13.domain.environment.step_return import StepReturn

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
    def of(state: S, action: A, step_return: StepReturn[S]) -> "Experience[S, A]":
        return Experience(state, action, step_return.reward, step_return.state_new,
                           step_return.is_terminal, step_return.is_fail)

    @staticmethod
    def no_term(state: S, action: A, reward: float, state_new: S) -> "Experience[S, A]":
        return Experience(state, action, reward, state_new, False, False)
