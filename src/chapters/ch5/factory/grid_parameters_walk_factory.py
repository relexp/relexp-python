"""Builds chapter 5's 1-D random-walk parameters: absorbing fail at
x=1, terminal-success at x=5.

DELIBERATE DEVIATION FROM JAVA: the Java builder call is
``.xMax(1).xMax(5)`` -- almost certainly a copy-paste typo for
``.xMin(1).xMax(5)`` -- which sets ``xMax`` twice (second call wins) and
leaves ``xMin`` at Java's ``int`` default of 0. This is verified harmless
given the walk's actually-reachable state set ({2,3,4}, per
``StartStateSupplierWalk``): both x_min=0 and x_min=1 clip identically
for every state ``step()`` is ever called from. Since the chapter's own
constants (fail at x=1, terminal-success at x=5) clearly intend a walk
spanning x=1..5, this uses the semantically-intended x_min=1 rather than
reproducing the accidental x_min=0.
"""
from __future__ import annotations

from src.chapters.ch5.implem.walk.random_walk_parameters import RandomWalkParameters
from src.chapters.ch5.implem.walk.state_walk import StateWalk


def produce() -> RandomWalkParameters:
    return RandomWalkParameters(
        terminal_non_fail_states={StateWalk.of(5)},
        fail_states={StateWalk.of(1)},
        x_min=1,
        x_max=5,
    )
