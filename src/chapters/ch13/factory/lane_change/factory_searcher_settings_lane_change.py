"""Lane-change MCTS search settings: ``test()`` (50,000 iterations, the
"4 steps/sec, max 3 sec" tree-depth cap of 16) and ``animation()`` (an
order of magnitude fewer iterations, out of scope for this port but kept
for structural parity).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters


def test() -> SearcherParameters:
    return SearcherParameters(
        uct_exploration=10.0,
        max_tree_depth=3 * 4 + 4,  # 4 steps per sec, max 3 sec
        max_depth=500,
        max_iterations=50_000,
        discount_normal=1.0,
        discount_defensive=0.5,
        learning_rate_normal=1.0,
        learning_rate_defensive=0.1,
    )


def animation() -> SearcherParameters:
    return dataclasses.replace(test(), max_iterations=5_000)
