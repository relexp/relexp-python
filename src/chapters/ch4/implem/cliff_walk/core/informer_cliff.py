"""Query informer for the Cliff Walk grid.

Java reference: chapters.ch4.implem.cliff_walk.core.InformerCliff
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\core\\InformerCliff.java)

Implements ``core.gridrl.InformerGridParamsI`` (which supplies
``is_terminal``/``validate_state_and_action``/``validate_terminal_state``
as concrete default methods). ``is_wall`` is always ``False`` -- Cliff has
no walls, off-grid moves simply clip to bounds (ch4-analysis.md section
6). ``environment_name`` returns the literal ``"Cliff"`` rather than
importing ``EnvironmentCliff.NAME`` to avoid a module-load cycle between
``core.environment_cliff`` and ``core.informer_cliff`` (same pattern as
chapter 3's ``InformerSplitting``).
"""
from __future__ import annotations

from src.chapters.ch4.implem.cliff_walk.core.environment_parameters_cliff import (
    EnvironmentParametersCliff,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid


class InformerCliff(InformerGridParamsI):
    def __init__(self, parameters: EnvironmentParametersCliff) -> None:
        self.parameters = parameters

    @staticmethod
    def create(parameters: EnvironmentParametersCliff) -> "InformerCliff":
        return InformerCliff(parameters)

    def environment_name(self) -> str:
        return "Cliff"

    def get_pos_x_min_max(self) -> tuple[int, int]:
        return self.parameters.pos_x_min_max

    def get_pos_y_min_max(self) -> tuple[int, int]:
        return self.parameters.pos_y_min_max

    def get_valid_actions(self) -> list[ActionGrid]:
        return self.parameters.valid_actions

    def is_terminal_non_fail(self, state: StateGrid) -> bool:
        return state in self.parameters.terminal_non_fail_states

    def is_fail(self, state: StateGrid) -> bool:
        return state in self.parameters.fail_states

    def is_wall(self, state: StateGrid) -> bool:
        return False

    def reward_at_terminal_pos(self, state: StateGrid) -> float:
        self.validate_terminal_state(state)
        return self.parameters.reward_at_fail_pos if self.is_fail(state) else self.parameters.reward_at_goal_pos

    def reward_move(self) -> float:
        return self.parameters.reward_move

    def is_valid_state(self, state: StateGrid) -> bool:
        x_min, x_max = self.parameters.pos_x_min_max
        y_min, y_max = self.parameters.pos_y_min_max
        return x_min <= state.x <= x_max and y_min <= state.y <= y_max

    def is_valid_action(self, action: ActionGrid) -> bool:
        return action in self.parameters.valid_actions

    def xy_min(self) -> tuple[int, int]:
        return (self.parameters.pos_x_min_max[0], self.parameters.pos_y_min_max[0])

    def xy_max(self) -> tuple[int, int]:
        return (self.parameters.pos_x_min_max[1], self.parameters.pos_y_min_max[1])
