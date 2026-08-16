"""Tests for chapters.ch11's ``CriticMemoryLunar`` -- a single RBF network
estimating state value V(s).

Java reference: chapters.ch11.domain.agent.memory.CriticMemoryLunar
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\agent\\memory\\CriticMemoryLunar.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestAgentCriticMemory.java.

Assumed module path: ``src/chapters/ch11/domain/agent/critic_memory_lunar.py``
(``CriticMemoryLunar`` with ``zero_weights(agent_parameters,
trainer_parameters, env_parameters)`` factory, ``read(state) -> float``,
``fit(data: TrainDataErr)``, attribute ``memory`` (the wrapped
``RbfNetwork``)).
"""
import dataclasses

import pytest

from src.chapters.ch11.domain.agent.critic_memory_lunar import CriticMemoryLunar
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.core.gadget.training.train_data_err import TrainDataErr

TOL = 0.9
N_FITS = 10
LEARNING_RATE = 0.5


@pytest.fixture
def env_parameters():
    return produce_default_env()


@pytest.fixture
def agent_parameters(env_parameters):
    return new_default_agent_params(env_parameters)


@pytest.fixture
def trainer_parameters():
    return dataclasses.replace(new_default_trainer_params(), learning_rate_critic=LEARNING_RATE, n_fits=N_FITS)


@pytest.fixture
def memory(agent_parameters, trainer_parameters, env_parameters):
    return CriticMemoryLunar.zero_weights(agent_parameters, trainer_parameters, env_parameters)


def _fit_memory(memory, state, v_target):
    in_ = as_input(state)
    for _ in range(N_FITS):
        error = v_target - memory.read(state)
        data = TrainDataErr.empty()
        data.add_list_in(in_, error)
        memory.fit(data)


def test_memory_has_one_weight_per_kernel(agent_parameters, trainer_parameters, env_parameters):
    critic_memory = CriticMemoryLunar.zero_weights(agent_parameters, trainer_parameters, env_parameters)
    assert critic_memory.memory.n_kernels() == agent_parameters.n_kernels_y * agent_parameters.n_kernels_speed


def test_read_any_state_is_zero_for_a_zero_weight_memory(memory, env_parameters):
    for _ in range(10):
        state = StateLunar.random_pos_and_zero_speed(env_parameters)
        assert memory.read(state) == pytest.approx(0.0, abs=0.0)


def test_fit_one_state_converges_toward_target(memory):
    state = StateLunar.of(0.5, 0.5)
    v_target = 10
    _fit_memory(memory, state, v_target)
    assert memory.read(state) == pytest.approx(v_target, abs=TOL)


def test_fit_two_states_with_different_y_converge_independently(memory):
    states = [StateLunar.of(5, 0), StateLunar.of(1, 0)]
    v_targets = [10.0, 1.0]
    for state, v_target in zip(states, v_targets):
        _fit_memory(memory, state, v_target)
    for state, v_target in zip(states, v_targets):
        assert memory.read(state) == pytest.approx(v_target, abs=TOL)


def test_fit_two_states_with_different_speeds_converge_independently(memory, env_parameters):
    states = [StateLunar.of(5, 0), StateLunar.of(5, env_parameters.spd_max)]
    v_targets = [10.0, 1.0]
    for state, v_target in zip(states, v_targets):
        _fit_memory(memory, state, v_target)
    for state, v_target in zip(states, v_targets):
        assert memory.read(state) == pytest.approx(v_target, abs=TOL)


def test_fit_all_states_to_a_common_target_then_probe_states_converge(memory, env_parameters):
    """RBF generalization: repeatedly fitting many random states toward a
    single target should also pull two specific probe states close to it."""
    v_target = 5
    for _ in range(500):
        state = StateLunar.random_pos_and_speed(env_parameters)
        _fit_memory(memory, state, v_target)

    for state in (StateLunar.of(5, 0), StateLunar.of(1, 0)):
        assert memory.read(state) == pytest.approx(v_target, abs=TOL)
