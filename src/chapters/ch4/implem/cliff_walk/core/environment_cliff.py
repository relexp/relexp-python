"""The Cliff Walk grid environment.

Implements ``core.gridrl.EnvironmentGridI``. ``step`` applies the action's
delta and clips to grid bounds (no walls); reward is the terminal reward
(if terminal, else 0) plus the unconditional per-step move reward.
"""
from __future__ import annotations

from src.chapters.ch4.implem.cliff_walk.core.environment_parameters_cliff import (
    EnvironmentParametersCliff,
)
from src.chapters.ch4.implem.cliff_walk.core.informer_cliff import InformerCliff
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentCliff:
    NAME = "Cliff"

    def __init__(self, informer: InformerCliff) -> None:
        self._informer = informer

    @staticmethod
    def of(parameters: EnvironmentParametersCliff) -> "EnvironmentCliff":
        return EnvironmentCliff(InformerCliff.create(parameters))

    def name(self) -> str:
        return EnvironmentCliff.NAME

    def informer(self) -> InformerCliff:
        return self._informer

    def step(self, s: StateGrid, a: ActionGrid) -> StepReturnGrid:
        self._informer.validate_state_and_action(s, a)
        s_next = self._get_next_state(s, a)
        is_fail = self._informer.is_fail(s_next)
        is_terminal = self._informer.is_terminal_non_fail(s_next) or is_fail
        reward = self._get_reward(s_next, is_terminal)
        return StepReturnGrid.of(s_next=s_next, is_fail=is_fail, is_terminal=is_terminal, reward=reward)

    def _get_next_state(self, s: StateGrid, a: ActionGrid) -> StateGrid:
        xy_min = self._informer.xy_min()
        xy_max = self._informer.xy_max()
        return s.apply_action(a).clip(xy_min, xy_max)

    def _get_reward(self, s_next: StateGrid, is_terminal: bool) -> float:
        r_terminal = self._informer.reward_at_terminal_pos(s_next) if is_terminal else 0.0
        return r_terminal + self._informer.reward_move()
