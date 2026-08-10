"""Query informer for the Blocked Road Lane environment.

Java reference: chapters.ch4.implem.blocked_road_lane.core.InformerRoadParams
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\core\\
 InformerRoadParams.java)

``reward_at_terminal_pos`` -- unlike Cliff/Treasure -- does NOT call
``validate_terminal_state`` first; it just checks ``is_fail`` and either
samples fresh from ``Normal(mean, std)`` (fail) or returns ``0.0`` (goal:
reaching the goal has no bonus in Road, only avoiding the fail state
matters, ch4-analysis.md section 6). ``std=0`` (the "fixed fail reward"
variant) degenerates to always returning exactly ``mean`` -- both variants
go through the SAME sampling code path, no special-casing needed.
"""
from __future__ import annotations

from src.chapters.ch4.implem.blocked_road_lane.core.environment_parameters_road import (
    EnvironmentParametersRoad,
)
from src.core.gadget.normal_distribution.normal_sampler import NormalSampler
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid


class InformerRoadParams(InformerGridParamsI):
    def __init__(self, parameters: EnvironmentParametersRoad) -> None:
        self.parameters = parameters

    @staticmethod
    def create(parameters: EnvironmentParametersRoad) -> "InformerRoadParams":
        return InformerRoadParams(parameters)

    def environment_name(self) -> str:
        return "Road"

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
        return self._sample_fail_reward() if self.is_fail(state) else 0.0

    def _sample_fail_reward(self) -> float:
        mean_and_std = self.parameters.reward_at_fail_pos
        return NormalSampler.of(mean_and_std.mean, mean_and_std.std).generate_sample()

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
