"""Static layout/reward configuration for the chapter-3 "splitting path" grid.

Java reference: chapters.ch3.implem.splitting_path_problem.EnvironmentParametersSplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\EnvironmentParametersSplitting.java)

Java is a Lombok ``@Builder @With record``. Translated as a frozen
dataclass -- construction always goes through
``factory.environment_parameters_splitting_factory.produce()``, so no
builder/with-er boilerplate is warranted in Python.

``split_state`` is kept as a ``frozenset[StateGrid]`` holding exactly one
element (mirroring Java's odd ``Set<StateGrid> splitState`` field) rather
than a bare ``StateGrid``, for structural parity with the Java record --
see ch3-test-notes.md's "Unresolved ambiguities" item 5.

``reward_at_fail_pos`` mirrors Java's ``rewardAtFailPos`` field, which is
present in the record but never actually read by ``InformerSplitting``
(it always returns 0 for fail states without consulting this field) --
kept for structural parity even though chapter 3 never exercises it (no
fail states exist in this chapter's grid).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class EnvironmentParametersSplitting:
    pos_x_min_max: tuple[int, int]
    pos_y_min_max: tuple[int, int]
    valid_actions: list[ActionGrid]
    terminal_non_fail_states: set[StateGrid]
    fail_states: set[StateGrid]
    wall_states: set[StateGrid]
    split_state: frozenset[StateGrid]
    states_except_split: set[StateGrid]
    reward_at_goal_pos: Callable[[StateGrid], float]
    reward_at_fail_pos: float
    reward_move: float
