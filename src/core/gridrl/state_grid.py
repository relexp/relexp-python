"""An immutable (x, y) integer coordinate in a grid environment.

Java reference: core.gridrl.StateGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateGrid.java)

Java wraps a private ``VariablesGrid(x, y)`` and hand-writes
``equals``/``hashCode`` purely to work around Lombok/record boilerplate.
The idiomatic Python translation is a plain ``@dataclass(frozen=True)``
with ``x``/``y`` fields, which is hashable and value-equal for free --
usable directly as a dict/set key, exactly like Java's ``StateGrid`` is
used as ``Set<StateGrid>``/``Map<StateGrid, Double>`` keys throughout
``core.gridrl`` and chapter 3.

Java's trivial ``PosXyInt(x, y)`` record (used only for ``clip``'s
min/max bounds) is not translated as a dedicated class per
ch3-analysis.md section 4 -- plain ``(x, y)`` int tuples are used
instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.action_grid import ActionGrid
from src.core.util.math_util import clip


@dataclass(frozen=True)
class StateGrid:
    x: int
    y: int

    @staticmethod
    def of(x: int, y: int) -> "StateGrid":
        return StateGrid(x, y)

    def apply_action(self, action: ActionGrid) -> "StateGrid":
        """Returns a NEW state offset by ``action``'s (delta_x, delta_y), unclipped."""
        return StateGrid.of(self.x + action.delta_x, self.y + action.delta_y)

    def clip(self, xy_min: tuple[int, int], xy_max: tuple[int, int]) -> "StateGrid":
        """Clamps each axis independently to ``[xy_min, xy_max]``."""
        x_min, y_min = xy_min
        x_max, y_max = xy_max
        return StateGrid.of(
            int(clip(self.x, x_min, x_max)),
            int(clip(self.y, y_min, y_max)),
        )
