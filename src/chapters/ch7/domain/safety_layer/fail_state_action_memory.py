"""Set of previously-failing (state, action) pairs for the chapter-7 safety layer.

``get_non_fail_actions`` starts from every valid action reported by the
environment's informer and removes whichever actions are known to fail
from the queried state -- it filters by state equality, not merely by
action, so a fail recorded at one state never leaks into another's set.
"""
from __future__ import annotations

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies


class FailStateActionMemory:
    def __init__(self, dependencies: TrainerGridDependencies, fails: set[StateActionGrid]) -> None:
        self.dependencies = dependencies
        self.fails = fails

    @staticmethod
    def of(dependencies: TrainerGridDependencies,
           fails: set[StateActionGrid]) -> "FailStateActionMemory":
        return FailStateActionMemory(dependencies, fails)

    @staticmethod
    def empty(dependencies: TrainerGridDependencies) -> "FailStateActionMemory":
        return FailStateActionMemory.of(dependencies, set())

    def contains(self, sa: StateActionGrid) -> bool:
        return sa in self.fails

    def add(self, sa: StateActionGrid) -> None:
        self.fails.add(sa)

    def size(self) -> int:
        return len(self.fails)

    def get_non_fail_actions(self, s: StateGrid) -> list[ActionGrid]:
        valid_actions = list(self.dependencies.environment.informer().get_valid_actions())
        for sa in self.fails:
            if sa.state == s and sa.action in valid_actions:
                valid_actions.remove(sa.action)
        return valid_actions

    def __repr__(self) -> str:
        lines = [str(sa) for sa in self.fails]
        return "Fail memory:\n" + "\n".join(lines)
