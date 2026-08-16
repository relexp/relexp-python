"""Tests for chapters.ch11's ``ActorMemoryLunar`` -- two RBF networks
(mean, log-std) sharing one kernel grid, backing the Gaussian policy.

Java reference: chapters.ch11.domain.agent.memory.ActorMemoryLunar
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\agent\\memory\\ActorMemoryLunar.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestAgentActorMemory.java.

DEVIATION FROM JAVA (documented per this agent's brief, ch11-analysis.md
sections 4/10): Java's ``actorMeanAndLogStd(state)`` (returning a raw
``MeanAndLogStd`` pair) is NOT translated -- per the analysis, it has no
remaining purpose once ``AgentLunar.gradientMeanAndLogStd`` is
implemented as a single call to
``NormalDistributionGradientCalculator.gradient(action, mean, std)``. The
Java tests that read raw ``logStd`` directly are translated here instead
through the ``std = exp(logStd)`` transform already exposed by
``actor_mean_and_std`` -- exactly equivalent since ``exp`` is monotonic:
Java's ``logStd == 0`` becomes ``std == exp(0) == 1``, and Java's
``0 < logStd < 5*init`` becomes ``1 < std < exp(5*init)``.

``TestMeanStd.java``'s cases (``MeanAndStd.of``, ``GradientMeanAndLogStd.clip``)
are NOT duplicated here -- they are already covered by
``tests/core/gadget/math/test_mean_and_std.py`` and
``tests/core/nextlevelrl/gradient/test_gradient_mean_and_log_std.py``.

Assumed module path: ``src/chapters/ch11/domain/agent/actor_memory_lunar.py``
(``ActorMemoryLunar`` with ``create(agent_parameters, trainer_parameters,
env_parameters)`` factory, ``fit(data_mean, data_std)``,
``actor_mean_and_std(state) -> MeanAndStd``).
"""
import math

import pytest

from src.chapters.ch11.domain.agent.actor_memory_lunar import ActorMemoryLunar
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd

import dataclasses

INIT_WEIGHT_LOG_STD = 0.25


@pytest.fixture
def env_parameters():
    return produce_default_env()


@pytest.fixture
def trainer_parameters():
    return new_default_trainer_params()


@pytest.fixture
def memory_zero_std(env_parameters, trainer_parameters):
    ap = dataclasses.replace(new_default_agent_params(env_parameters), init_weight_log_std=0.0)
    return ActorMemoryLunar.create(ap, trainer_parameters, env_parameters)


@pytest.fixture
def memory_nonzero_std(env_parameters, trainer_parameters):
    ap = dataclasses.replace(
        new_default_agent_params(env_parameters), init_weight_log_std=INIT_WEIGHT_LOG_STD)
    return ActorMemoryLunar.create(ap, trainer_parameters, env_parameters)


def test_actor_mean_and_std_zero_init_gives_mean_zero_and_std_exactly_one(memory_zero_std, env_parameters):
    for _ in range(100):
        state = StateLunar.random_pos_and_speed(env_parameters)
        mean_and_std = memory_zero_std.actor_mean_and_std(state)
        assert mean_and_std.mean == pytest.approx(0.0, abs=0.0)
        assert mean_and_std.std == pytest.approx(math.exp(0.0), abs=1e-9)


def test_actor_mean_and_std_nonzero_init_gives_positive_bounded_std(memory_nonzero_std, env_parameters):
    """Raw log-std output is positive but bounded (RBF activation sum
    over the normalized kernel weights cannot exceed the constant init
    weight by more than a generous margin) -- ported with the same loose
    upper bound Java uses (5x), not tightened, since the exact bound
    depends on kernel-grid normalization internals not pinned here."""
    for _ in range(100):
        state = StateLunar.random_pos_and_speed(env_parameters)
        mean_and_std = memory_nonzero_std.actor_mean_and_std(state)
        assert mean_and_std.mean == pytest.approx(0.0, abs=0.0)
        assert mean_and_std.std > math.exp(0.0)
        assert mean_and_std.std < math.exp(INIT_WEIGHT_LOG_STD * 5)


def test_fit_toward_positive_gradient_increases_mean_and_std(memory_zero_std, env_parameters):
    state = StateLunar.random_pos_and_speed(env_parameters)
    adv = 1.0
    grad = GradientMeanAndLogStd.of(1.0, 2.0)
    before = memory_zero_std.actor_mean_and_std(state)

    data_mean = TrainDataErr.empty()
    data_std = TrainDataErr.empty()
    in_ = as_input(state)
    data_mean.add_list_in(in_, grad.mean * adv)
    data_std.add_list_in(in_, grad.std * adv)
    memory_zero_std.fit(data_mean, data_std)

    after = memory_zero_std.actor_mean_and_std(state)
    assert after.mean > before.mean
    assert after.std > before.std
