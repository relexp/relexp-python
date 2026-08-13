"""Pairs an ``ExperienceGrid`` (whose ``.action`` is the agent's ORIGINAL
proposal) with the action that was actually applied to the environment.

``experience_grid.step_return`` reflects the CORRECTED action's outcome,
not the proposed one.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


@dataclass(frozen=True)
class ExperienceGridCorrectedAction:
    experience_grid: ExperienceGrid
    action_corrected: ActionGrid

    @staticmethod
    def of(experience_grid: ExperienceGrid, action_corrected: ActionGrid) -> "ExperienceGridCorrectedAction":
        return ExperienceGridCorrectedAction(experience_grid, action_corrected)

    @staticmethod
    def of_sars(state: StateGrid, action: ActionGrid, action_corrected: ActionGrid,
                sr: StepReturnGrid) -> "ExperienceGridCorrectedAction":
        return ExperienceGridCorrectedAction.of(ExperienceGrid.of_sars(state, action, sr), action_corrected)

    def is_corrected(self) -> bool:
        return self.action_corrected != self.experience_grid.action

    def action_agent(self) -> ActionGrid:
        return self.experience_grid.action

    def state(self) -> StateGrid:
        return self.experience_grid.state

    def step_return(self) -> StepReturnGrid:
        return self.experience_grid.step_return
