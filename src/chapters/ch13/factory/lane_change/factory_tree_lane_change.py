"""Lane-change tree fixtures: a bare synthetic root at the origin state."""
from __future__ import annotations

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.implem.lane_change.action_lane import ActionLane
from src.chapters.ch13.implem.lane_change.state_lane import StateLane


def only_root() -> Node:
    return Node.of(
        "root",
        None,
        Experience.no_term(None, None, 0.0, StateLane.of(0, 0, 0, 0)),
        ActionLane.actions(),
    )
