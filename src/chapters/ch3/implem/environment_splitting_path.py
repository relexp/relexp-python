"""The chapter-3 "splitting path" grid environment.

Java reference: chapters.ch3.implem.splitting_path_problem.EnvironmentSplittingPath
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\EnvironmentSplittingPath.java)

Implements ``core.gridrl.EnvironmentGridI`` (``name``, ``step``,
``informer``). ``step`` logic (preserve exactly, see ch3-analysis.md
section 6): apply the action's delta and clip to grid bounds to get a
candidate next state; if that candidate is a wall, fall back to the
ORIGINAL state (not the clipped candidate); terminal/fail flags are
determined from the resulting state; reward is the terminal reward (if
terminal) PLUS the move reward -- additive, not either/or (move reward
happens to be 0 in this chapter, but the formula matters for reuse by
chapters 5/6).

Exposes ``parameters`` as a plain attribute (used by
``run/ch3/runner_policy_evaluator_splitting_path.py`` to build the policy
map, mirroring Java's ``dependencies.environment().getParameters()``).
"""
from __future__ import annotations

from src.chapters.ch3.implem.environment_parameters_splitting import (
    EnvironmentParametersSplitting,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentSplittingPath:
    NAME = "Splitting"

    def __init__(
        self, parameters: EnvironmentParametersSplitting, informer: InformerSplitting
    ) -> None:
        self.parameters = parameters
        self._informer = informer

    @staticmethod
    def of(parameters: EnvironmentParametersSplitting) -> "EnvironmentSplittingPath":
        return EnvironmentSplittingPath(parameters, InformerSplitting.create(parameters))

    def name(self) -> str:
        return EnvironmentSplittingPath.NAME

    def informer(self) -> InformerSplitting:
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
