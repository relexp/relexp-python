"""A single experience (transition) in a grid environment.

Java reference: core.gridrl.ExperienceGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\ExperienceGrid.java)

Java is a ``record(state, action, stepReturn, Optional<ActionGrid>
actionNext)`` with ``ofSars``/``ofSarsa`` factories and several derived
accessors delegating to ``stepReturn``. Python translates
``Optional<ActionGrid>`` as ``action_next: Optional[ActionGrid] = None``
(ch4-analysis.md section 4).

``of_sars`` (no next action) is used by Q-Learning's episode loop;
``of_sarsa`` (next action present) is used by Sarsa's -- building a Sarsa
experience via ``of_sars`` instead of ``of_sarsa`` would silently drop the
on-policy target action and is a translation bug, not a valid variant
(ch4-analysis.md section 6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


@dataclass(frozen=True)
class ExperienceGrid:
    state: StateGrid
    action: ActionGrid
    step_return: StepReturnGrid
    action_next: Optional[ActionGrid] = None

    @staticmethod
    def of_sars(state: StateGrid, action: ActionGrid, sr: StepReturnGrid) -> "ExperienceGrid":
        return ExperienceGrid(state, action, sr, None)

    @staticmethod
    def of_sarsa(state: StateGrid, action: ActionGrid, sr: StepReturnGrid,
                 action_next: ActionGrid) -> "ExperienceGrid":
        return ExperienceGrid(state, action, sr, action_next)

    def is_action_next_present(self) -> bool:
        return self.action_next is not None

    def reward(self) -> float:
        return self.step_return.reward

    def is_transition_to_terminal(self) -> bool:
        return self.step_return.is_terminal

    def is_transition_to_fail(self) -> bool:
        return self.step_return.is_fail

    def state_next(self) -> StateGrid:
        return self.step_return.s_next
