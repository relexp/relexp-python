"""Structural interface every MCTS scenario environment must satisfy: a
single ``step(state, action) -> StepReturn`` method. Duck-typed (a
``typing.Protocol``) since nothing in this chapter uses ``isinstance``
against it.
"""
from __future__ import annotations

from typing import Generic, Protocol, TypeVar

from src.chapters.ch13.domain.environment.step_return import StepReturn

S = TypeVar("S")
A = TypeVar("A")


class EnvironmentI(Protocol, Generic[S, A]):
    def step(self, state: S, action: A) -> StepReturn[S]: ...
