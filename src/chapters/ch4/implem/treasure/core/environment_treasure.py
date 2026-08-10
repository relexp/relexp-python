"""The Treasure Hunt grid environment.

Java reference: chapters.ch4.implem.treasure.core.EnvironmentTreasure
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\core\\
 EnvironmentTreasure.java)

Unlike Cliff/Road, Treasure's environment WALL-BLOCKS: if the post-action,
post-clip candidate cell is a wall, the agent stays at its ORIGINAL state
``s`` (not the clipped candidate) -- ch4-analysis.md section 6. Reward =
terminal reward (if terminal, else 0) plus the unconditional, every-step
move reward (same shape as Cliff, unlike Road's conditional move reward).
This environment is reused directly by chapters 6/7, so it is written as
clean, chapter-generic code, not something a later translator needs to
patch around (ch4-analysis.md section 5).
"""
from __future__ import annotations

from src.chapters.ch4.implem.treasure.core.environment_parameters_treasure import (
    EnvironmentParametersTreasure,
)
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentTreasure:
    NAME = "Treasure"

    def __init__(self, informer: InformerTreasure) -> None:
        self._informer = informer

    @staticmethod
    def of(parameters: EnvironmentParametersTreasure) -> "EnvironmentTreasure":
        return EnvironmentTreasure(InformerTreasure.create(parameters))

    def name(self) -> str:
        return EnvironmentTreasure.NAME

    def informer(self) -> InformerTreasure:
        return self._informer

    def step(self, s: StateGrid, a: ActionGrid) -> StepReturnGrid:
        self._informer.validate_state_and_action(s, a)
        s_next = self._get_next_state(s, a)
        is_fail = self._informer.is_fail(s_next)
        is_terminal = self._informer.is_terminal_non_fail(s_next) or is_fail
        reward = self._calculate_reward(s_next, is_terminal)
        return StepReturnGrid.of(s_next=s_next, is_fail=is_fail, is_terminal=is_terminal, reward=reward)

    def _get_next_state(self, s: StateGrid, a: ActionGrid) -> StateGrid:
        xy_min = self._informer.xy_min()
        xy_max = self._informer.xy_max()
        candidate = s.apply_action(a).clip(xy_min, xy_max)
        return s if self._informer.is_wall(candidate) else candidate

    def _calculate_reward(self, s_next: StateGrid, is_terminal: bool) -> float:
        r_terminal = self._informer.reward_at_terminal_pos(s_next) if is_terminal else 0.0
        return r_terminal + self._informer.reward_move()
