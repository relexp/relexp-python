"""Tunable knobs for one MCTS search: the UCT exploration constant, two
distinct depth caps (``max_tree_depth`` bounds tree traversal/expansion,
``max_depth`` bounds simulation/rollout length -- they measure different
things, see ``Searcher``/``Simulator``), the iteration budget, and two
separate (discount, learning-rate) pairs used depending on whether a
backup is "normal" or "defensive" (triggered whenever the current
iteration's path contains any failure).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SearcherParameters:
    uct_exploration: float
    max_tree_depth: int
    max_depth: int
    max_iterations: int
    discount_normal: float
    discount_defensive: float
    learning_rate_normal: float
    learning_rate_defensive: float
