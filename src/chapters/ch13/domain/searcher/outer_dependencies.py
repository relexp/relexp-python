"""Everything a scenario must supply to build a full MCTS search: its
searcher settings, its environment (``step(state, action) -> StepReturn``),
a node-naming function (must produce unique-enough names -- used as
Graphviz node IDs), and a rollout policy for the simulation phase.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters

S = TypeVar("S")
A = TypeVar("A")


@dataclass
class OuterDependencies(Generic[S, A]):
    searcher_settings: SearcherParameters
    environment: object
    name_function: Callable[[Experience[S, A]], str]
    rollout_policy: Callable[[S], A]
