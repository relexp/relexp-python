"""Abstract query interface describing a grid environment's static layout.

Java reference: core.gridrl.InformerGridParamsI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\InformerGridParamsI.java)

Java is an interface with several abstract query methods plus three
default methods that carry real, reusable logic (``isTerminal``,
``validateStateAndAction``, ``validateTerminalState``). Because those
defaults are shared verbatim by every concrete informer (chapter 3's
``InformerSplitting``, and future chapters 4-7's informers), this is
translated as an ``abc.ABC`` with concrete (non-abstract) methods for the
three default behaviors -- a bare ``typing.Protocol`` cannot supply
shared implementation to structurally-conforming subclasses, and
reimplementing the logic per chapter would duplicate shared core
behavior (CLAUDE.md: "Do not create chapter-local copies of shared core
functionality").

Java's ``Preconditions.checkArgument`` failures are translated as
``ValueError``, consistent with the rest of this codebase (see
tests/chapters/ch2/test_function_fitter.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


class InformerGridParamsI(ABC):
    @abstractmethod
    def environment_name(self) -> str:
        ...

    @abstractmethod
    def get_pos_x_min_max(self) -> tuple[int, int]:
        ...

    @abstractmethod
    def get_pos_y_min_max(self) -> tuple[int, int]:
        ...

    @abstractmethod
    def get_valid_actions(self) -> list[ActionGrid]:
        ...

    @abstractmethod
    def is_terminal_non_fail(self, state: StateGrid) -> bool:
        ...

    @abstractmethod
    def is_fail(self, state: StateGrid) -> bool:
        ...

    @abstractmethod
    def is_wall(self, state: StateGrid) -> bool:
        ...

    @abstractmethod
    def is_valid_state(self, state: StateGrid) -> bool:
        ...

    @abstractmethod
    def is_valid_action(self, action: ActionGrid) -> bool:
        ...

    @abstractmethod
    def reward_at_terminal_pos(self, state: StateGrid) -> float:
        ...

    @abstractmethod
    def reward_move(self) -> float:
        ...

    @abstractmethod
    def xy_min(self) -> tuple[int, int]:
        ...

    @abstractmethod
    def xy_max(self) -> tuple[int, int]:
        ...

    def is_terminal(self, state: StateGrid) -> bool:
        return self.is_terminal_non_fail(state) or self.is_fail(state)

    def validate_state_and_action(self, s: StateGrid, a: ActionGrid) -> None:
        if not self.is_valid_state(s):
            raise ValueError(f"invalid state={s}")
        if not self.is_valid_action(a):
            raise ValueError(f"invalid action={a}")

    def validate_terminal_state(self, state: StateGrid) -> None:
        terminal = self.is_terminal_non_fail(state) or self.is_fail(state)
        if not terminal:
            raise ValueError(f"invalid state={state}, shall be terminal")
