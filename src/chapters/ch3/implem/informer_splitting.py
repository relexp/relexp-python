"""Query informer for the chapter-3 "splitting path" grid.

Java reference: chapters.ch3.implem.splitting_path_problem.InformerSplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\InformerSplitting.java)

Implements ``core.gridrl.InformerGridParamsI`` (which supplies
``is_terminal``/``validate_state_and_action``/``validate_terminal_state``
as concrete default methods), plus two chapter-3-specific extras
(``is_at_split``, ``get_all_states``) used by the policies and the random
start-state supplier.
"""
from __future__ import annotations

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid


class InformerSplitting(InformerGridParamsI):
    def __init__(self, parameters: EnvironmentParametersSplitting) -> None:
        self.parameters = parameters

    @staticmethod
    def create(parameters: EnvironmentParametersSplitting) -> "InformerSplitting":
        return InformerSplitting(parameters)

    def environment_name(self) -> str:
        return "SplittingPath"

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
        return state in self.parameters.wall_states

    def reward_at_terminal_pos(self, state: StateGrid) -> float:
        self.validate_terminal_state(state)
        return 0.0 if self.is_fail(state) else self.parameters.reward_at_goal_pos(state)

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

    def is_at_split(self, s: StateGrid) -> bool:
        return s in self.parameters.split_state

    def get_all_states(self) -> set[StateGrid]:
        return set(self.parameters.states_except_split) | set(self.parameters.split_state)
