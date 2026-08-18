"""Assembles the full ``OuterDependencies`` bundle for the lane_change
scenario. ``runner()`` and ``lane_test()`` are identical (both use the
50,000-iteration ``test()`` search settings); ``animation()`` swaps in the
reduced-iteration animation search settings, out of scope for this port
but kept for structural parity.
"""
from __future__ import annotations

from src.chapters.ch13.domain.searcher.outer_dependencies import OuterDependencies
from src.chapters.ch13.factory.lane_change import factory_searcher_settings_lane_change
from src.chapters.ch13.factory.lane_change.factory_name_function_lane_change import rand_5_digit_lane
from src.chapters.ch13.factory.lane_change.factory_rollout_policy_lane_change import zero_or_random
from src.chapters.ch13.factory.lane_change.lane_change_parameters_factory import produce
from src.chapters.ch13.implem.lane_change.environment_lane import EnvironmentLane


def lane_test() -> OuterDependencies:
    return OuterDependencies(
        searcher_settings=factory_searcher_settings_lane_change.test(),
        environment=EnvironmentLane.create(produce()),
        name_function=rand_5_digit_lane,
        rollout_policy=zero_or_random,
    )


def runner() -> OuterDependencies:
    return lane_test()


def animation() -> OuterDependencies:
    return OuterDependencies(
        searcher_settings=factory_searcher_settings_lane_change.animation(),
        environment=EnvironmentLane.create(produce()),
        name_function=rand_5_digit_lane,
        rollout_policy=zero_or_random,
    )
