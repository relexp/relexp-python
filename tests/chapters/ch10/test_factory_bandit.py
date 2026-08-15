"""Tests for chapters.ch10.factory.{FactoryAgentParametersBandit,
FactoryEnvironmentParametersBandit, FactoryTrainerParameters}.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\factory\\):
FactoryAgentParametersBandit.java, FactoryEnvironmentParametersBandit.java,
FactoryTrainerParameters.java.

No Java tests exist for any factory class (ch10-analysis.md section 7).
Added per this agent's spec: a translation slip in these hand-typed
constants would silently distort ``RunnerTrainerBandit``'s plotted output
without any other test catching it (ch10-analysis.md section 9's own
flag, mirroring ch9's TrainDataLinearFitterFactory precedent).

Values (ch10-analysis.md section 2/3):
  FactoryAgentParametersBandit: high_left -> z=[3,1], equal -> z=[1,1],
    high_right -> z=[1,3].
  FactoryEnvironmentParametersBandit: REWARD_COIN=1, HIGH_PROB=0.9,
    MODERATE_PROB=0.6; very_high_left/right_probability,
    high_left/right_probability derived from those.
  FactoryTrainerParameters (renamed FactoryTrainerParametersBandit for
    clarity, per ch10-analysis.md section 9 -- both bandit and cannon
    have a "FactoryTrainerParameters*"): for_test (lr=0.1, n=100),
    high_learning_rate_few_epis (lr=0.9, n=100),
    low_learning_rate_many_epis (lr=0.01, n=10000),
    moderate_learning_rate_moderate_epis (lr=0.1, n=500).

Assumed module paths:
``src/chapters/ch10/factory/factory_agent_parameters_bandit.py``,
``src/chapters/ch10/factory/factory_environment_parameters_bandit.py``,
``src/chapters/ch10/factory/factory_trainer_parameters_bandit.py``.
"""
import pytest

from src.chapters.ch10.factory.factory_agent_parameters_bandit import (
    equal_probability,
    high_left_probability,
    high_right_probability,
)
from src.chapters.ch10.factory.factory_environment_parameters_bandit import (
    HIGH_PROB,
    MODERATE_PROB,
    REWARD_COIN,
    high_left_probability as env_high_left_probability,
    high_right_probability as env_high_right_probability,
    very_high_left_probability,
    very_high_right_probability,
)
from src.chapters.ch10.factory.factory_trainer_parameters_bandit import (
    for_test,
    high_learning_rate_few_epis,
    low_learning_rate_many_epis,
    moderate_learning_rate_moderate_epis,
)


def test_agent_parameters_high_left_probability():
    assert high_left_probability().z_array_init == pytest.approx([3.0, 1.0])


def test_agent_parameters_equal_probability():
    assert equal_probability().z_array_init == pytest.approx([1.0, 1.0])


def test_agent_parameters_high_right_probability():
    assert high_right_probability().z_array_init == pytest.approx([1.0, 3.0])


def test_environment_parameters_constants():
    assert REWARD_COIN == pytest.approx(1)
    assert HIGH_PROB == pytest.approx(0.9)
    assert MODERATE_PROB == pytest.approx(0.6)


def test_environment_parameters_very_high_left_probability():
    p = very_high_left_probability()
    assert p.prob_coin_left_arm == pytest.approx(0.9)
    assert p.reward_coin == pytest.approx(1)
    assert p.prob_coin_right_arm() == pytest.approx(0.1)


def test_environment_parameters_very_high_right_probability():
    p = very_high_right_probability()
    assert p.prob_coin_left_arm == pytest.approx(0.1)
    assert p.reward_coin == pytest.approx(1)


def test_environment_parameters_high_left_probability_uses_moderate_prob():
    p = env_high_left_probability()
    assert p.prob_coin_left_arm == pytest.approx(0.6)


def test_environment_parameters_high_right_probability_uses_moderate_prob():
    p = env_high_right_probability()
    assert p.prob_coin_left_arm == pytest.approx(0.4)


def test_trainer_parameters_for_test():
    p = for_test()
    assert p.learning_rate == pytest.approx(0.1)
    assert p.n_episodes == 100


def test_trainer_parameters_high_learning_rate_few_epis():
    p = high_learning_rate_few_epis()
    assert p.learning_rate == pytest.approx(0.9)
    assert p.n_episodes == 100


def test_trainer_parameters_low_learning_rate_many_epis():
    p = low_learning_rate_many_epis()
    assert p.learning_rate == pytest.approx(0.01)
    assert p.n_episodes == 10_000


def test_trainer_parameters_moderate_learning_rate_moderate_epis():
    p = moderate_learning_rate_moderate_epis()
    assert p.learning_rate == pytest.approx(0.1)
    assert p.n_episodes == 500
