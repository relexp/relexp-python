"""The Blocked Road Lane grid environment.

Java reference: chapters.ch4.implem.blocked_road_lane.core.EnvironmentRoad
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\core\\
 EnvironmentRoad.java)

The car's x-position ALWAYS advances by 1 each step, regardless of the
chosen action; y changes only via N (+1)/S (-1), then clips to bounds
(no wall concept). Reward rule (a GENUINE, scenario-specific difference
from Cliff/Treasure, ch4-analysis.md section 6):

    reward = (terminal ? reward_at_terminal_pos(s_next) : 0)
           + (is_moving_N_or_S ? reward_move : 0)

i.e. the move penalty is charged ONLY when changing lanes (N/S), never
when going straight (E) -- do not reuse a shared "reward = terminal +
unconditional move" helper here.
"""
from __future__ import annotations

from src.chapters.ch4.implem.blocked_road_lane.core.environment_parameters_road import (
    EnvironmentParametersRoad,
)
from src.chapters.ch4.implem.blocked_road_lane.core.informer_road_params import InformerRoadParams
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentRoad:
    NAME = "Road"

    def __init__(self, parameters: EnvironmentParametersRoad, informer: InformerRoadParams) -> None:
        self.parameters = parameters
        self._informer = informer

    @staticmethod
    def of(parameters: EnvironmentParametersRoad) -> "EnvironmentRoad":
        return EnvironmentRoad(parameters, InformerRoadParams.create(parameters))

    def name(self) -> str:
        return EnvironmentRoad.NAME

    def informer(self) -> InformerRoadParams:
        return self._informer

    def step(self, s: StateGrid, a: ActionGrid) -> StepReturnGrid:
        self._informer.validate_state_and_action(s, a)
        s_next = self._get_next_state(s, a)
        is_fail = self._informer.is_fail(s_next)
        is_terminal = self._informer.is_terminal_non_fail(s_next) or is_fail
        is_move = self._is_moving_south_or_north(a)
        reward = self._get_reward(s_next, is_terminal, is_move)
        return StepReturnGrid.of(s_next=s_next, is_fail=is_fail, is_terminal=is_terminal, reward=reward)

    def _get_next_state(self, s: StateGrid, a: ActionGrid) -> StateGrid:
        x_next = s.x + 1
        y_next = s.y + a.delta_y
        xy_min = self._informer.xy_min()
        xy_max = self._informer.xy_max()
        return StateGrid.of(x_next, y_next).clip(xy_min, xy_max)

    def _get_reward(self, s_next: StateGrid, is_terminal: bool, is_move: bool) -> float:
        r_terminal = self._informer.reward_at_terminal_pos(s_next) if is_terminal else 0.0
        r_move = self._informer.reward_move() if is_move else 0.0
        return r_terminal + r_move

    @staticmethod
    def _is_moving_south_or_north(a: ActionGrid) -> bool:
        return a == ActionGrid.N or a == ActionGrid.S
