"""Tests for chapters.ch10.bandit.domain.environment.EnvironmentBandit.

Java reference: chapters.ch10.bandit.domain.environment.EnvironmentBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\environment\\EnvironmentBandit.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestEnvironmentBandit.java.

step(action): samples a coin toss with probCoinLeftArm for LEFT or
(1-probCoinLeftArm) for RIGHT; reward is rewardCoin if a coin was won,
else 0.0. Unseeded uniform randomness (ch10-analysis.md section 6) --
these tests use statistical assertions over 100 draws, matching the
Java test's style, rather than a fixed seed.

Assumed module paths:
``src/chapters/ch10/bandit/domain/environment/environment_bandit.py`` --
class ``EnvironmentBandit`` with ``.of(parameters)``,
``.step(action: ActionBandit) -> StepReturnBandit``.
``src/chapters/ch10/factory/factory_environment_parameters_bandit.py``
-- ``very_high_left_probability()``/``very_high_right_probability()``.
"""
import pytest

from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.environment_bandit import EnvironmentBandit
from src.chapters.ch10.factory.factory_environment_parameters_bandit import (
    very_high_left_probability,
    very_high_right_probability,
)

N_ITER = 100
GOOD_SUM = 80


@pytest.fixture
def environment_left_better():
    return EnvironmentBandit.of(very_high_left_probability())


@pytest.fixture
def environment_right_better():
    return EnvironmentBandit.of(very_high_right_probability())


def _step_returns(environment, action, n=N_ITER):
    return [environment.step(action) for _ in range(n)]


def test_given_left_better_then_action_left_more_reward(environment_left_better):
    sr_list = _step_returns(environment_left_better, ActionBandit.LEFT)
    sum_reward = sum(sr.reward for sr in sr_list)
    assert sum_reward > GOOD_SUM


def test_given_left_better_then_action_right_little_reward(environment_left_better):
    sr_list = _step_returns(environment_left_better, ActionBandit.RIGHT)
    sum_reward = sum(sr.reward for sr in sr_list)
    assert not sum_reward > GOOD_SUM


def test_given_right_better_then_action_left_little_reward(environment_right_better):
    sr_list = _step_returns(environment_right_better, ActionBandit.LEFT)
    sum_reward = sum(sr.reward for sr in sr_list)
    assert not sum_reward > GOOD_SUM


def test_given_right_better_then_action_right_much_reward(environment_right_better):
    sr_list = _step_returns(environment_right_better, ActionBandit.RIGHT)
    sum_reward = sum(sr.reward for sr in sr_list)
    assert sum_reward > GOOD_SUM


def test_step_reward_is_either_zero_or_reward_coin(environment_left_better):
    """Additional: reward must only ever take one of the two coin-toss
    outcomes (0.0 or reward_coin), never some other stray value."""
    sr_list = _step_returns(environment_left_better, ActionBandit.LEFT, n=50)
    for sr in sr_list:
        assert sr.reward in (0.0, 1.0)  # veryHighLeftProbability's rewardCoin == 1
        assert sr.is_coin == (sr.reward != 0.0)
