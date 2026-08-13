"""Pre-populates a ``SafetyLayer`` with the nine Treasure-grid
(state, action) pairs known to fail, used by the hard-coded-fail chapter-7
variant (the layer never learns; it is fixed at construction).
"""
from __future__ import annotations

from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

_FAIL_PAIRS: list[tuple[int, int, ActionGrid]] = [
    (1, 1, ActionGrid.S),
    (1, 1, ActionGrid.N),
    (2, 0, ActionGrid.W),
    (2, 2, ActionGrid.W),
    (6, 3, ActionGrid.E),
    (5, 1, ActionGrid.S),
    (6, 1, ActionGrid.S),
    (7, 1, ActionGrid.S),
    (8, 1, ActionGrid.S),
]


def produce(dependencies: TrainerGridDependencies) -> SafetyLayer:
    safety_layer = SafetyLayer.empty(dependencies)
    for x, y, action in _FAIL_PAIRS:
        safety_layer.add(StateActionGrid.of(StateGrid.of(x, y), action))
    return safety_layer
