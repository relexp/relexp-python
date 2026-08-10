"""Bridges chapter 5's Monte Carlo state/action types to chapter 3's grid
types and delegates stepping to chapter 3's already-translated
``EnvironmentSplittingPath`` -- introduces no new grid mechanics, only
type conversion and delegation.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch5.domain.environment.environment_mc import StepReturnMc
from src.chapters.ch5.implem.splitting.action_splitting_mc import ActionSplittingMc
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


def get_action_grid(action_mc: ActionSplittingMc) -> ActionGrid:
    return action_mc.action


def get_state_grid_mc(state_grid: StateGrid) -> StateSplittingMc:
    return StateSplittingMc.of(state_grid.x, state_grid.y)


def get_state_grid(state_mc: StateSplittingMc) -> StateGrid:
    return StateGrid.of(state_mc.x, state_mc.y)


@dataclass
class SplittingPathAdapter:
    environment: EnvironmentSplittingPath

    @staticmethod
    def of(environment: EnvironmentSplittingPath) -> "SplittingPathAdapter":
        return SplittingPathAdapter(environment)

    def step(self, state_mc: StateSplittingMc, action_mc: ActionSplittingMc) -> StepReturnMc:
        state = get_state_grid(state_mc)
        action = get_action_grid(action_mc)
        step_return = self.environment.step(state, action)
        return StepReturnMc.of(
            s_next=get_state_grid_mc(step_return.s_next),
            is_fail=step_return.is_fail,
            is_terminal=step_return.is_terminal,
            reward=step_return.reward,
        )
