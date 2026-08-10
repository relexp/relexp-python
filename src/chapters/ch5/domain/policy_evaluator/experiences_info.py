"""Determines whether a backward-walk position is the EARLIEST
forward-chronological occurrence of ``state`` within the episode -- i.e.
first-visit Monte Carlo's "first visit" test.

Re-scans the whole episode on every call (not memoized), matching the
Java source; if ``state`` never occurs in ``experiences`` the earliest
index defaults to 0.
"""
from __future__ import annotations

from typing import Any

from src.chapters.ch5.domain.environment.environment_mc import ExperienceMc


def is_first_visit(state: Any, list_position: int, experiences: list[ExperienceMc]) -> bool:
    i_first = next((i for i, exp in enumerate(experiences) if exp.state == state), 0)
    return list_position == i_first
