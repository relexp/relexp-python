"""The per-step result an n-step Sarsa update is built from.

``state_future``/``action_future`` default to ``None`` (the Python idiom
for Java's ``Optional.empty()``, mirroring ``ExperienceGrid.action_next``)
when the backup horizon reaches past the end of the episode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class MultiStepResultGrid:
    state: StateGrid
    action: ActionGrid
    sum_rewards: float
    state_future: Optional[StateGrid] = None
    action_future: Optional[ActionGrid] = None

    def is_state_future_present(self) -> bool:
        return self.state_future is not None
