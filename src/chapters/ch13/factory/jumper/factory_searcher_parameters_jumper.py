"""Jumper MCTS search settings: the small ``test()`` defaults used by every
test/end-to-end run, and a ``runner()`` variant that overrides the
iteration count and the exploration/defensive-backup knobs on top of
``test()`` (normal discount/learning-rate stay fixed at 1.0/1.0 in every
shipped runner configuration).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters
from src.chapters.ch13.factory.jumper.runner_settings import RunnerSettings


def test() -> SearcherParameters:
    return SearcherParameters(
        uct_exploration=1.0,
        max_tree_depth=5,
        max_depth=500,
        max_iterations=100,
        discount_normal=1.0,
        discount_defensive=0.5,
        learning_rate_normal=1.0,
        learning_rate_defensive=0.1,
    )


def runner(max_iterations: int, runner_settings: RunnerSettings) -> SearcherParameters:
    return dataclasses.replace(
        test(),
        max_iterations=max_iterations,
        uct_exploration=runner_settings.uct_exploration,
        discount_defensive=runner_settings.discount_defensive,
        learning_rate_defensive=runner_settings.learning_rate_defensive,
    )
