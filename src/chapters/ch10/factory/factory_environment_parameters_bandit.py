"""Preset bandit environment parameters (coin-toss probabilities/payout)."""
from __future__ import annotations

from src.chapters.ch10.bandit.domain.environment.environment_parameters_bandit import (
    EnvironmentParametersBandit,
)

REWARD_COIN = 1
HIGH_PROB = 0.9
MODERATE_PROB = 0.6


def very_high_left_probability() -> EnvironmentParametersBandit:
    return EnvironmentParametersBandit.of(HIGH_PROB, REWARD_COIN)


def very_high_right_probability() -> EnvironmentParametersBandit:
    return EnvironmentParametersBandit.of(1 - HIGH_PROB, REWARD_COIN)


def high_left_probability() -> EnvironmentParametersBandit:
    return EnvironmentParametersBandit.of(MODERATE_PROB, REWARD_COIN)


def high_right_probability() -> EnvironmentParametersBandit:
    return EnvironmentParametersBandit.of(1 - MODERATE_PROB, REWARD_COIN)
